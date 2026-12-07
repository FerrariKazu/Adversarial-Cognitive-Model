"""``rhan.kaggle.environment_check`` on a mock ``/kaggle`` tree and ``rhan.kaggle.artifact_storage`` against a recording store.

No Kaggle, no GPU and no network are needed: the Kaggle root is a parameter, secrets come from an explicit mapping, and the HF store is a stand-in with the
``HfApi`` methods the real store calls.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError, DependencyUnavailable, IntegrityError
from rhan.core.hashing import sha256_file
from rhan.kaggle import artifact_storage as AS
from rhan.kaggle import environment_check as EC
from rhan.kaggle.checkpoint_manager import seal
from rhan.orchestration.preflight import FAIL, OK, SKIP, WARN
from rhan.storage.base import ArtifactStore, UploadPolicy

from test_kaggle_handover import make_run                                                  # noqa: E402  (tests/ is on the path)


def kaggle_tree(tmp_path, *, working=True, inputs=()):
    root = tmp_path / "kaggle"
    if working:
        (root / "working").mkdir(parents=True)
    for name, files in inputs:
        for f in files:
            p = root / "input" / name / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 10)
    return root


def by_name(rep):
    return {c.name: c for c in rep.checks}


# ---------------------------------------------------------------------------------------------------------------------- detection and inputs
def test_a_kaggle_notebook_is_recognised_by_its_variable_or_its_working_directory(tmp_path):
    assert not EC.detect(tmp_path / "none", {}).on_kaggle
    assert EC.detect(tmp_path / "none", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}).run_type == "Interactive"
    assert EC.detect(tmp_path / "none", {"KAGGLE_KERNEL_RUN_TYPE": "Batch"}).on_kaggle
    root = kaggle_tree(tmp_path)
    e = EC.detect(root, {})
    assert e.on_kaggle and e.working == root / "working" and e.input == root / "input" and e.runs_dir == root / "working" / "rhan_runs"


def test_inputs_are_classified_by_what_is_in_them(tmp_path):
    root = kaggle_tree(tmp_path, inputs=[("co3d-subset", [f"apple/{i}/img{j}.jpg" for i in range(3) for j in range(4)]), ("dino-weights", ["model.safetensors"]),
                                         ("empty-ds", [])])
    (root / "input" / "empty-ds").mkdir(parents=True, exist_ok=True)
    run, cache = make_run(root / "input" / "earlier-output")
    seal(root / "input" / "earlier-output", run, cache)
    ins = {d.name: d for d in EC.list_inputs(EC.detect(root, {}))}
    assert {n: d.kind() for n, d in ins.items()} == {"co3d-subset": "images", "dino-weights": "other", "empty-ds": "empty", "earlier-output": "rhan-state"}
    assert ins["co3d-subset"].n_images == 12 and ins["co3d-subset"].bytes == 120 and not ins["co3d-subset"].truncated
    assert EC.list_inputs(EC.detect(tmp_path / "nowhere", {})) == []


def test_a_scan_that_hits_its_limit_says_so(tmp_path, monkeypatch):
    root = kaggle_tree(tmp_path, inputs=[("big", [f"{i}.png" for i in range(30)])])
    env = EC.detect(root, {})
    d = EC.list_inputs(env, limit=10)[0]
    assert d.truncated and d.n_files == 10 and d.to_dict()["truncated"] is True
    assert "30 files" in EC.check_inputs(env).detail                                           # under the default limit the count is exact
    monkeypatch.setattr(EC, "SCAN_LIMIT", 10)
    assert "10+ files" in EC.check_inputs(env).detail                                          # a lower bound is marked as one


def test_data_root_is_suggested_only_when_exactly_one_input_is_an_image_dataset(tmp_path):
    one = kaggle_tree(tmp_path / "one", inputs=[("co3d", ["a/1.jpg", "a/2.jpg"]), ("w", ["m.safetensors"])])
    assert EC.suggest_paths(EC.detect(one, {}), "r")["data_root"] == str(one / "input" / "co3d")
    two = kaggle_tree(tmp_path / "two", inputs=[("a", ["1.jpg"]), ("b", ["2.jpg"])])
    none = kaggle_tree(tmp_path / "none", inputs=[("w", ["m.safetensors"])])
    for root in (two, none):
        p = EC.suggest_paths(EC.detect(root, {}), "r")
        assert "REPLACE-WITH" in p["data_root"], "an undecidable data root must stay a placeholder that preflight rejects"
    p = EC.suggest_paths(EC.detect(one, {}), "r")
    assert p["run_dir"] == str(one / "working" / "rhan_runs" / "r") and p["cache_root"] == str(one / "working" / "feature_cache") and p["work_root"] == str(one / "temp" / "rhan")
    assert EC.runtime_overrides(EC.detect(one, {}), "r") == [f"data.cache_root={p['cache_root']}", f"data.data_root={p['data_root']}"]


def test_the_suggested_overrides_are_accepted_by_the_config_loader_and_are_not_part_of_the_run_identity(tmp_path):
    from rhan.orchestration.cli import apply_overrides
    from rhan.orchestration.configs import RunConfig
    root = kaggle_tree(tmp_path, inputs=[("co3d", ["a/1.jpg"])])
    base = RunConfig()
    over = RunConfig.from_dict(apply_overrides(base.to_dict(), EC.runtime_overrides(EC.detect(root, {}))))
    assert over.data["cache_root"].endswith("feature_cache") and over.data["data_root"].endswith("co3d")
    assert over.identity_hash() == base.identity_hash()


# ---------------------------------------------------------------------------------------------------------------------- the checks
def test_working_dir_check_distinguishes_missing_ok_nearly_full_and_full(tmp_path):
    missing = EC.detect(tmp_path / "none", {})
    assert EC.check_working(missing).status == FAIL and "does not exist" in EC.check_working(missing).detail
    root = kaggle_tree(tmp_path)
    env = EC.detect(root, {})
    (root / "working" / "f.bin").write_bytes(bytes(1000))
    gib = 1000 / 2 ** 30
    assert EC.check_working(env, cap_gib=gib * 10).status == OK
    assert EC.check_working(env, cap_gib=gib * 1.2).status == WARN                          # >= 75 % of the cap
    c = EC.check_working(env, cap_gib=gib * 0.9)
    assert c.status == FAIL and c.data["cap_gib"] == pytest.approx(gib * 0.9)
    assert not list((root / "working").glob(".rhan_write_probe*")), "the write probe must clean up after itself"


def test_previous_state_check_reports_a_usable_state_a_broken_one_and_none(tmp_path):
    root = kaggle_tree(tmp_path)
    env = EC.detect(root, {})
    assert EC.check_previous_state(env).status == SKIP
    out = root / "input" / "nb-output"
    run, cache = make_run(out)
    seal(out, run, cache, session_index=3)
    c = EC.check_previous_state(env)
    assert c.status == OK and "session 3" in c.detail and "restore" in c.detail and c.data["run_name"] == "rhan-t" and c.data["base"] == str(out)
    broken = root / "input" / "other" / "rhan_state"
    broken.mkdir(parents=True)
    (broken / "x.json").write_text("{")
    assert EC.check_previous_state(env).status == WARN and "ignored" in EC.check_previous_state(env).detail
    (out / "rhan_state" / "rhan-t.json").write_text("{")
    c = EC.check_previous_state(env)
    assert c.status == FAIL and c.required and "none is usable" in c.detail


def test_session_budget_check_fails_on_a_budget_with_no_working_time_and_warns_when_short():
    ok = EC.check_session_budget(5, 20, environ={})
    assert ok.status == OK and "4.67 h of work" in ok.detail and ok.required and "not readable from here" in ok.detail
    assert EC.check_session_budget(1.0, 60, environ={}).status == FAIL
    assert EC.check_session_budget(0.5, 5, environ={}).status == WARN
    assert EC.check_session_budget(None, None, environ={"RHAN_SESSION_HOURS": "nope"}).status == FAIL


def test_the_token_is_reported_as_present_or_absent_and_its_value_never_appears(tmp_path):
    env = EC.detect(kaggle_tree(tmp_path), {})
    assert EC.check_hf_token(env, {}).status == SKIP
    tok = "hf_SECRETVALUE123"
    c = EC.check_hf_token(env, {"HF_TOKEN": tok})
    assert c.status == OK and tok not in c.detail and tok not in json.dumps(c.to_dict())


def test_the_whole_environment_report_on_a_mock_tree(tmp_path):
    root = kaggle_tree(tmp_path, inputs=[("co3d", ["a/1.jpg"])])
    rep = EC.check_environment(root, expect_gpus=None, gpu_smoke=False, hours=5, safety_minutes=20, environ={"KAGGLE_KERNEL_RUN_TYPE": "Batch", "HF_TOKEN": "t"})
    names = by_name(rep)
    assert rep.ok and {"kaggle_env", "working_dir", "inputs", "previous_state", "session_budget", "gpu", "ram", "hf_token"} <= set(names)
    assert names["kaggle_env"].status == OK and "Batch" in names["kaggle_env"].detail and rep.meta["on_kaggle"] is True
    bad = EC.check_environment(tmp_path / "missing", expect_gpus=None, gpu_smoke=False, environ={})
    assert not bad.ok and by_name(bad)["working_dir"].status == FAIL and "BLOCKED: working_dir" in bad.render()
    rep2 = EC.check_environment(root, expect_gpus=2, gpu_smoke=False, environ={})
    assert by_name(rep2)["gpu"].required                                                    # a 2-GPU run needs 2 GPUs (this machine has none: so the report is not ok)


def test_the_command_line_exits_zero_or_two(tmp_path, capsys):
    root = kaggle_tree(tmp_path)
    assert EC.main(["--root", str(root), "--expect-gpus", "0", "--no-gpu-smoke", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert EC.main(["--root", str(tmp_path / "missing"), "--expect-gpus", "0", "--no-gpu-smoke"]) == 2
    assert "working_dir" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------------- secrets and the HF store
class FakeApi:
    def __init__(self):
        self.created, self.uploads = [], []

    def create_repo(self, repo_id, repo_type="model", private=True, exist_ok=True):
        self.created.append((repo_id, repo_type, private))

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model", **kw):
        self.uploads.append((path_in_repo, Path(path_or_fileobj).read_bytes()))


def test_secrets_come_from_the_environment_and_a_missing_kaggle_client_means_none():
    assert AS.get_secret("HF_TOKEN", {"HF_TOKEN": "abc"}) == "abc"
    assert AS.get_secret("HF_TOKEN", {}, try_kaggle=True) is None                          # kaggle_secrets is not importable here
    assert AS.get_secret("HF_TOKEN", {"HF_TOKEN": ""}, try_kaggle=False) is None


def test_the_kaggle_secret_client_is_used_when_present_and_a_failing_client_means_none(monkeypatch):
    import sys
    import types
    mod = types.ModuleType("kaggle_secrets")

    class Client:
        def get_secret(self, name):
            return {"HF_TOKEN": "from-kaggle"}[name]
    mod.UserSecretsClient = Client
    monkeypatch.setitem(sys.modules, "kaggle_secrets", mod)
    assert AS.get_secret("HF_TOKEN", {}) == "from-kaggle"
    assert AS.get_secret("HF_TOKEN", {"HF_TOKEN": "env-wins"}) == "env-wins"
    assert AS.get_secret("OTHER", {}) is None                                               # KeyError inside the client: "no secret"


def test_a_missing_huggingface_hub_is_a_clear_dependency_error(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "huggingface_hub" else real(name, *a, **k))
    with pytest.raises(DependencyUnavailable, match="pip install huggingface_hub"):
        AS.make_hf_store("me/repo", token="t")


def test_the_hf_store_needs_a_valid_repo_and_a_token_or_an_injected_api():
    with pytest.raises(ConfigError, match="owner/name"):
        AS.make_hf_store("no-slash", api=FakeApi())
    with pytest.raises(ConfigError, match="no Hugging Face token"):
        AS.make_hf_store("me/repo", environ={}, try_kaggle=False)
    st = AS.make_hf_store("me/repo", api=FakeApi(), token="t")
    assert st.repo_id == "me/repo" and st.private is True


# ---------------------------------------------------------------------------------------------------------------------- publishing a bundle
class Recorder(ArtifactStore):
    name = "rec"

    def __init__(self, policy=None):
        self.policy = policy or UploadPolicy.default()
        self.calls = []

    def put_file(self, local, key, category="checkpoint", datasets=()):
        self.policy.check(category, datasets)
        self.calls.append((key, category, tuple(datasets), Path(local).read_bytes()))
        return key

    def get_file(self, key, local):
        raise NotImplementedError

    def exists(self, key):
        return any(c[0] == key for c in self.calls)

    def list(self, prefix=""):
        return [c[0] for c in self.calls if c[0].startswith(prefix)]


def make_bundle(root: Path, dataset="synthetic", extra=()):
    files = {"RUN.json": b"{}", "stages/S1_semantic_perception/manifest.json": b'{"a":1}', "stages/S1_semantic_perception/head.pt": b"weights",
             "stages/S1_semantic_perception/logits.npy": b"logits", **dict(extra)}
    for rel, data in files.items():
        p = root / "files" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (root / "EXPORT.json").write_text(json.dumps({"dataset_id": dataset}))
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in sorted(root.rglob("*")) if p.is_file() and p.name != "MANIFEST.sha256"]
    (root / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    return root


def test_publishing_uploads_each_file_under_its_category_and_the_manifest_last(tmp_path):
    b = make_bundle(tmp_path / "bundle")
    st = Recorder()
    rep = AS.publish_bundle(b, st, prefix="runs/r1/")
    keys = [c[0] for c in st.calls]
    assert rep.complete and rep.uploaded == keys and keys[-2:] == ["runs/r1/EXPORT.json", "runs/r1/MANIFEST.sha256"] and keys[0].startswith("runs/r1/")
    cats = {c[0].split("/", 2)[-1]: c[1] for c in st.calls}
    assert cats["RUN.json"] == "config" and cats["stages/S1_semantic_perception/manifest.json"] == "manifest" and cats["stages/S1_semantic_perception/head.pt"] == "checkpoint"
    assert cats["stages/S1_semantic_perception/logits.npy"] == "logits" and cats["MANIFEST.sha256"] == "manifest"
    assert all(c[2] == ("synthetic",) for c in st.calls) and rep.manifest_sha256 == sha256_file(b / "MANIFEST.sha256") and rep.bytes_uploaded > 0


def test_a_refused_category_is_reported_and_the_manifest_is_then_not_uploaded(tmp_path):
    b = make_bundle(tmp_path / "bundle", dataset="some-unreviewed-dataset")
    st = Recorder()
    rep = AS.publish_bundle(b, st)
    assert not rep.complete and any("head.pt" in k for k in rep.refused) and any("logits.npy" in k for k in rep.refused)
    assert all("reviewed" in v or "licence" in v for v in rep.refused.values())
    uploaded = [c[0] for c in st.calls]
    assert "MANIFEST.sha256" not in uploaded and "EXPORT.json" not in uploaded, "a partial upload must not carry a manifest that makes it look complete"
    assert "RUN.json" in uploaded and "stages/S1_semantic_perception/manifest.json" in uploaded       # what IS allowed still goes up


def test_a_raw_image_in_a_bundle_is_never_uploaded_whatever_the_dataset_rights(tmp_path):
    b = make_bundle(tmp_path / "bundle", extra=[("stages/S0_features/frame.JPG", b"pixels")])
    st = Recorder()
    rep = AS.publish_bundle(b, st)
    assert any("frame.JPG" in k for k in rep.refused) and not any(c[0].endswith(".JPG") for c in st.calls) and not rep.complete


def test_a_damaged_or_unanchored_bundle_is_not_uploaded_at_all(tmp_path):
    b = make_bundle(tmp_path / "bundle")
    st = Recorder()
    anchor = sha256_file(b / "MANIFEST.sha256")
    assert AS.publish_bundle(b, st, dry_run=True, expect_manifest_sha256=anchor).complete
    with pytest.raises(IntegrityError, match="expected hash"):
        AS.publish_bundle(b, st, expect_manifest_sha256="0" * 64)
    (b / "files" / "stages" / "S1_semantic_perception" / "head.pt").write_bytes(b"tampered")
    with pytest.raises(IntegrityError, match="does not verify"):
        AS.publish_bundle(b, st)
    (b / "MANIFEST.sha256").unlink()
    with pytest.raises(IntegrityError):
        AS.publish_bundle(b, st)
    assert st.calls == []


def test_a_dry_run_contacts_nothing_but_applies_the_real_policy(tmp_path):
    ok = make_bundle(tmp_path / "ok")
    st0 = Recorder()
    rep = AS.publish_bundle(ok, st0, dry_run=True)
    assert st0.calls == []
    assert rep.dry_run and rep.complete and len(rep.uploaded) == 6
    unreviewed = make_bundle(tmp_path / "unreviewed", dataset="some-unreviewed-dataset")
    st = Recorder()
    rep2 = AS.publish_bundle(unreviewed, st, dry_run=True)
    assert st.calls == [] and not rep2.complete and any("head.pt" in k for k in rep2.refused)


def test_publishing_through_the_hf_store_uses_the_api_and_respects_the_policy(tmp_path):
    api = FakeApi()
    st = AS.make_hf_store("me/repo", api=api, token="t")
    rep = AS.publish_bundle(make_bundle(tmp_path / "b"), st, prefix="x")
    assert rep.complete and api.created == [("me/repo", "model", True)] and {k for k, _ in api.uploads} == set(rep.uploaded)
    assert api.uploads[-1][0] == "x/MANIFEST.sha256"
    api2 = FakeApi()
    rep2 = AS.publish_bundle(make_bundle(tmp_path / "b2", dataset="unreviewed"), AS.make_hf_store("me/repo", api=api2, token="t"))
    assert not rep2.complete and all("head.pt" not in k for k, _ in api2.uploads)


def test_no_token_means_a_refusal_per_file_not_a_crash(tmp_path):
    st = AS.make_hf_store("me/repo", api=FakeApi(), token="")                                  # api injected, token empty
    st.token = ""
    rep = AS.publish_bundle(make_bundle(tmp_path / "b"), st)
    assert not rep.complete and all("HF_TOKEN" in v for v in rep.refused.values()) and rep.uploaded == []


def test_the_command_line_dry_run_lists_without_a_token(tmp_path, capsys):
    b = make_bundle(tmp_path / "b")
    assert AS.main(["--bundle", str(b), "--hf-repo", "me/repo", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["complete"] and len(out["uploaded"]) == 6
    assert AS.main(["--bundle", str(tmp_path / "missing"), "--hf-repo", "me/repo", "--dry-run"]) == 2
