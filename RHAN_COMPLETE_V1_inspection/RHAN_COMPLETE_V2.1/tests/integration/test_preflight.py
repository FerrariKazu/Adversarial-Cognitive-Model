"""Preflight, the data pre-audit and the throughput benchmark: what is checked before a 5 h session starts, and what each check refuses.

The hardware is faked where it must be (two T4s, an A100, no GPU, little disk, a weights file on disk) so that the Kaggle-specific logic is exercised on any
machine.  What this cannot say is whether the real T4s behave: that is B-002 and is stated in LIMITATIONS, not hidden here.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rhan.core.errors import ConfigError, DataAuditError
from rhan.evaluation.blockers import BLOCKERS
from rhan.orchestration import preflight as pf
from rhan.orchestration.configs import RunConfig
from rhan.orchestration.preaudit import preaudit
from rhan.orchestration.preflight import FAIL, OK, SKIP, WARN, Check, PreflightReport, run_preflight
from rhan.training import benchmark as bm
from rhan.training.benchmark import Measurement
from rhan.training.gpu import DeviceInfo

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "integrated" / "smoke_cpu.yaml"
KAGGLE = ROOT / "configs" / "integrated" / "kaggle_t4x2.yaml"


def cfg_with(path: Path = SMOKE, **data) -> RunConfig:
    base = RunConfig.from_file(path).to_dict()
    return RunConfig.from_dict({**base, "data": {**base["data"], **data}})


def t4(i: int) -> DeviceInfo:
    return DeviceInfo(i, "Tesla T4", 15102.0, (7, 5))


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [])


# ------------------------------------------------------------------------------------------------------------------ the report
def test_a_smoke_preflight_passes_states_its_limitations_and_writes_strict_json(tmp_path, no_gpu):
    rep = run_preflight(cfg_with(), tmp_path / "run")
    assert rep.ok and rep.render().splitlines()[-1] == "PREFLIGHT OK: no required check failed"
    names = [c.name for c in rep.checks]
    for need in ("python", "package:numpy", "package:torch", "gpu", "disk", "ram", "run_dir", "scope", "data", "encoder", "upload_rights", "determinism", "open_blockers"):
        assert need in names
    assert rep.get("gpu").status == WARN and not rep.get("gpu").required, "no GPU is a statement, not an error, when none was demanded"
    assert rep.get("scope").status == WARN and "plumbing only" in rep.get("scope").detail
    assert rep.get("data").status == OK and rep.get("encoder").status == SKIP
    assert rep.get("open_blockers").status == WARN and set(rep.get("open_blockers").data) == set(BLOCKERS), "every open blocker is listed, every time"
    saved = json.loads((tmp_path / "run" / "preflight" / "preflight.json").read_text())
    assert saved["ok"] is True and [c["name"] for c in saved["checks"]] == names and saved["meta"]["config_hash"] == cfg_with().identity_hash()
    assert all(c["status"] in (OK, WARN, FAIL, SKIP) for c in saved["checks"])


def test_only_a_failed_required_check_blocks(tmp_path):
    soft = PreflightReport([Check("a", OK, ""), Check("b", FAIL, "optional thing broke", required=False), Check("c", WARN, "")], {})
    assert soft.ok and "(optional)" in soft.render() and soft.render().endswith("PREFLIGHT OK: no required check failed")
    hard = PreflightReport([Check("a", OK, ""), Check("gpu", FAIL, "no CUDA device", required=True)], {})
    assert not hard.ok and hard.render().splitlines()[-1] == "PREFLIGHT BLOCKED: gpu"
    with pytest.raises(ConfigError, match="preflight failed: gpu"):
        pf.require_ok(hard)
    pf.require_ok(soft)


def test_a_missing_required_package_blocks(monkeypatch):
    real = pf._version
    monkeypatch.setattr(pf, "_version", lambda m: None if m == "scipy" else real(m))
    checks = {c.name: c for c in pf.check_packages(cfg_with().data_config())}
    assert checks["package:scipy"].status == FAIL and checks["package:scipy"].required and "missing" in checks["package:scipy"].detail
    assert not checks["package:timm"].required and checks["package:timm"].status in (OK, SKIP), "the DINOv2 loader is never required for the synthetic fixture"
    real_cfg = cfg_with(kind="png", encoder="dinov2-b14").data_config()
    assert {c.name: c.required for c in pf.check_packages(real_cfg)}["package:timm"], "but it is needed for real images with the real encoder"


# ------------------------------------------------------------------------------------------------------------------ GPUs (faked)
def test_two_t4s_are_recognised_and_use_fp16_not_bf16(monkeypatch):
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [t4(0), t4(1)])
    checks = {c.name: c for c in pf.check_gpus(2, smoke=False)}
    assert checks["gpu"].status == OK and checks["gpu"].required and "Tesla T4 14.7 GiB sm_75" in checks["gpu"].detail
    assert checks["amp_dtype"].data["dtype"] == "torch.float16" and "no bf16" in checks["amp_dtype"].detail, "sm_75 has no bf16 tensor cores: fp16 + loss scaling"
    assert checks["nccl"].status in (OK, WARN)


def test_the_wrong_number_of_gpus_blocks_only_when_a_number_was_demanded(monkeypatch):
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [t4(0)])
    wrong = pf.check_gpus(2, smoke=False)[0]
    assert wrong.status == FAIL and wrong.required and "expected 2" in wrong.detail
    free = pf.check_gpus(None, smoke=False)[0]
    assert free.status == OK and not free.required, "nothing was demanded: one GPU is simply reported"
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [])
    assert pf.check_gpus(2, smoke=False)[0].status == FAIL and pf.check_gpus(None, smoke=False)[0].status == WARN


def test_an_ampere_class_gpu_gets_bf16(monkeypatch):
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [DeviceInfo(0, "A100", 40000.0, (8, 0))])
    amp = next(c for c in pf.check_gpus(None, smoke=False) if c.name == "amp_dtype")
    assert amp.data["dtype"] == "torch.bfloat16" and "T4-class" not in amp.detail
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [DeviceInfo(0, "A100", 40000.0, (8, 0)), t4(1)])
    assert next(c for c in pf.check_gpus(None, smoke=False) if c.name == "amp_dtype").data["dtype"] == "torch.float16", "one T4 in the mix: the weakest device decides"


@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has a real GPU, so the faked-device failure cannot be provoked")
def test_a_gpu_that_cannot_run_a_kernel_is_a_failed_check_not_an_exception(monkeypatch):
    monkeypatch.setattr("rhan.training.gpu.discover_devices", lambda: [t4(0)])
    smoke = next(c for c in pf.check_gpus(None, smoke=True) if c.name == "gpu_smoke:0")
    assert smoke.status == FAIL and smoke.required and smoke.detail, "the failure is reported with its reason"


# ------------------------------------------------------------------------------------------------------------------ disk, run directory, scope
@pytest.mark.parametrize("free_gib,status", [(100.0, OK), (5.0, OK), (3.0, WARN), (2.0, WARN), (1.9, FAIL), (0.0, FAIL)])
def test_disk_thresholds(monkeypatch, tmp_path, free_gib, status):
    monkeypatch.setattr(pf.shutil, "disk_usage", lambda p: SimpleNamespace(free=int(free_gib * 2 ** 30), total=2 ** 40, used=0))
    c = pf.check_disk(tmp_path)
    assert c.status == status and c.required and abs(c.data["free_gib"] - free_gib) < 0.01


def test_on_kaggle_the_disk_check_names_the_working_directory_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert pf.is_kaggle() and "capped at ~20 GiB" in pf.check_disk(tmp_path).detail
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    if not Path("/kaggle/working").exists():
        assert not pf.is_kaggle() and "capped" not in pf.check_disk(tmp_path).detail


def test_the_run_directory_check_recognises_resume_and_refuses_a_mixed_run(smoke_copy, tmp_path):
    new = pf.check_run_dir(tmp_path / "fresh", smoke_copy.cfg)
    assert new.status == OK and new.data == {"existing": False}
    same = pf.check_run_dir(smoke_copy.dir, smoke_copy.cfg)
    assert same.status == OK and "resume is possible" in same.detail and same.data["same_identity"]
    other_seed = RunConfig.from_dict({**smoke_copy.cfg.to_dict(), "seed": smoke_copy.cfg.seed + 1})
    mixed = pf.check_run_dir(smoke_copy.dir, other_seed)
    assert mixed.status == FAIL and mixed.required and "DIFFERENT seed/config" in mixed.detail and "results are never mixed" in mixed.detail
    runtime_only = RunConfig.from_dict({**smoke_copy.cfg.to_dict(), "max_session_seconds": 600.0})
    assert pf.check_run_dir(smoke_copy.dir, runtime_only).status == OK, "a different session limit is the same experiment"


def test_an_unwritable_run_directory_blocks(tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    c = pf.check_run_dir(blocker / "run", cfg_with())
    assert c.status == FAIL and "not writable" in c.detail


def test_a_development_claim_on_a_standin_route_is_refused_twice():
    """Once when the configuration is built, and again by preflight itself (defence in depth: a config assembled some other way still cannot pass)."""
    for kw in (dict(scope="development"), dict(scope="development", kind="png", data_root="", encoder="random-projection")):
        with pytest.raises(ConfigError, match="scope='development' needs real data and the pinned frozen encoder"):
            cfg_with(**kw)
        forced = cfg_with(**{k: v for k, v in kw.items() if k != "scope"}).data_config()
        object.__setattr__(forced, "scope", "development")                           # bypass validation on purpose
        c = pf.check_scope(forced)
        assert c.status == FAIL and c.required and "smoke fixtures cannot support a development claim" in c.detail
    ok = pf.check_scope(cfg_with(KAGGLE).data_config())
    assert ok.status == OK and "scope=development" in ok.detail
    assert pf.check_scope(cfg_with(kind="png", data_root="", encoder="random-projection").data_config()).status == WARN


# ------------------------------------------------------------------------------------------------------------------ data and encoder
def test_the_kaggle_config_as_shipped_cannot_pass_preflight_until_the_user_attaches_data(tmp_path, no_gpu):
    rep = run_preflight(RunConfig.from_file(KAGGLE), tmp_path / "run", expect_gpus=2)
    assert not rep.ok
    failed = {c.name: c for c in rep.checks if c.status == FAIL and c.required}
    assert set(failed) >= {"gpu", "data", "encoder"}, sorted(failed)
    assert "still the placeholder" in failed["data"].detail and "Add Input" in failed["data"].detail
    assert "still the placeholder" in failed["encoder"].detail and "REPLACE-WITH" in failed["encoder"].detail
    assert rep.get("encoder_pin") is not None if any(c.name == "encoder_pin" for c in rep.checks) else True
    assert "expected 2" not in failed["gpu"].detail and "no CUDA device" in failed["gpu"].detail


@pytest.mark.parametrize("kw,needle", [(dict(kind="co3d", data_root=""), "needs data_root"), (dict(kind="co3d", data_root="/definitely/not/here"), "does not exist"),
                                       (dict(kind="feature_store", cache_root="/definitely/not/here", class_names=["a", "b"]), "feature store not usable")])
def test_a_data_route_without_data_is_refused_with_its_reason(kw, needle):
    c = pf.check_data(cfg_with(**kw).data_config(), deep=False)
    assert c.status == FAIL and c.required and needle in c.detail


def test_a_png_route_without_a_root_uses_the_generated_tree_and_says_it_is_plumbing(tmp_path):
    c = pf.check_data(cfg_with(kind="png", data_root="", encoder="random-projection").data_config(), deep=False)
    assert c.status == OK and "plumbing only" in c.detail
    (tmp_path / "cat").mkdir()
    (tmp_path / "dog").mkdir()
    ok = pf.check_data(cfg_with(kind="png", data_root=str(tmp_path), encoder="random-projection").data_config(), deep=False)
    assert ok.status == OK and "2 class directories" in ok.detail
    empty = tmp_path / "empty"
    empty.mkdir()
    assert pf.check_data(cfg_with(kind="png", data_root=str(empty), encoder="random-projection").data_config(), deep=False).status == FAIL


def test_the_encoder_pin_is_enforced_when_given_and_reported_when_not(tmp_path, monkeypatch):
    import hashlib
    w = tmp_path / "weights.safetensors"
    w.write_bytes(b"not really weights" * 100)
    good = hashlib.sha256(w.read_bytes()).hexdigest()
    base = dict(kind="png", data_root="", encoder="dinov2-b14", encoder_weights_file=str(w))
    ok = pf.check_encoder(cfg_with(**base, encoder_weights_sha256=good).data_config(), deep=False)
    assert [c.status for c in ok] == [OK] and "matches the pin" in ok[0].detail
    bad = pf.check_encoder(cfg_with(**base, encoder_weights_sha256="0" * 64).data_config(), deep=False)
    assert len(bad) == 1 and bad[0].status == FAIL and bad[0].required and "differs from the pinned" in bad[0].detail
    unpinned = pf.check_encoder(cfg_with(**base, encoder_weights_sha256="").data_config(), deep=True)
    assert unpinned[0].status == OK and "NOT compared with a pin: B-005" in unpinned[0].detail, "deep mode records the hash even when nothing is pinned"
    pin = next(c for c in unpinned if c.name == "encoder_pin")
    assert pin.status == WARN and not pin.required and "B-005" in pin.detail
    quick = pf.check_encoder(cfg_with(**base, encoder_weights_sha256="").data_config(), deep=False)
    assert "sha256" not in quick[0].detail, "the (slow) hash is only computed when asked for or when there is a pin to compare"
    missing = pf.check_encoder(cfg_with(**{**base, "encoder_weights_file": str(tmp_path / "nope")}).data_config(), deep=False)
    assert missing[0].status == FAIL and "does not exist" in missing[0].detail


def test_without_a_weights_file_the_hub_is_used_unless_offline(monkeypatch):
    cfg = cfg_with(kind="png", data_root="", encoder="dinov2-b14", encoder_weights_file="").data_config()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    online = pf.check_encoder(cfg, deep=False)[0]
    assert online.status == WARN and not online.required and "fetched from the hub" in online.detail and "attach the weights" in online.detail
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    offline = pf.check_encoder(cfg, deep=False)[0]
    assert offline.status == FAIL and offline.required and "HF_HUB_OFFLINE=1" in offline.detail
    standin = pf.check_encoder(cfg_with(kind="png", data_root="", encoder="random-projection").data_config(), deep=False)[0]
    assert standin.status == WARN and "NOT DINOv2" in standin.detail


def test_upload_rights_are_reported_for_the_dataset_in_use():
    syn = pf.check_storage(cfg_with().data_config())
    assert syn.status == OK and "generated by this package" in syn.detail
    uco3d = pf.check_storage(cfg_with(kind="uco3d", data_root="/x").data_config())
    assert uco3d.status == WARN and "NOT reviewed" in uco3d.detail and "raw images never are" in uco3d.detail, "a licensed dataset is not uploadable until someone reviews the licence"


def test_the_network_probe_never_blocks(monkeypatch):
    def refuse(*a, **k):
        raise OSError("blocked")
    monkeypatch.setattr(pf.socket, "create_connection", refuse)
    c = pf.check_network()
    assert c.status == SKIP and not c.required and "not reachable" in c.detail
    monkeypatch.setattr(pf.socket, "create_connection", lambda *a, **k: SimpleNamespace(close=lambda: None))
    assert pf.check_network().status == OK


# ------------------------------------------------------------------------------------------------------------------ the executed resume self-check
PNG = dict(kind="png", data_root="", encoder="random-projection", encoder_dim=32, encoder_image_size=56, device="cpu", scope="smoke")


def test_deep_preflight_executes_the_interrupted_extraction_and_records_it(tmp_path, no_gpu):
    rep = run_preflight(cfg_with(**PNG), tmp_path / "run", deep=True)
    c = rep.get("resume_selfcheck")
    assert c.status == OK and c.required and c.data["bitexact"] and c.data["shards"] == [3, 1, 2]
    rec = json.loads((tmp_path / "run" / "preflight" / "resume_check.json").read_text())
    assert rec["bitexact"] is True and rec["merkle_uninterrupted"] == rec["merkle_resumed"] and rec["n_images"] == 12 and rec["encoder_id"].startswith("random-projection")
    assert rep.meta["deep"] is True


def test_deep_preflight_catches_an_encoder_that_is_not_deterministic(tmp_path, monkeypatch, no_gpu):
    """The negative control: if the same images give different features each time, interrupted-and-resumed extraction cannot equal the uninterrupted one."""
    from rhan.encoders.adapters import RandomProjectionAdapter

    class Noisy(RandomProjectionAdapter):
        def tokens(self, x):
            cls, patches, inter = super().tokens(x)
            return cls + 1e-3 * torch.randn_like(cls), patches, inter

    monkeypatch.setattr("rhan.orchestration.stage_data.make_adapter", lambda cfg: Noisy(dim=cfg.encoder_dim, image_size=cfg.encoder_image_size, seed=cfg.data_seed))
    rep = run_preflight(cfg_with(**PNG), tmp_path / "run", deep=True)
    c = rep.get("resume_selfcheck")
    assert c.status == FAIL and c.required and "DIFFERS" in c.detail and "do not trust resume" in c.detail
    assert not rep.ok and json.loads((tmp_path / "run" / "preflight" / "resume_check.json").read_text())["bitexact"] is False


def test_deep_preflight_has_nothing_to_resume_on_the_synthetic_route(tmp_path, no_gpu):
    c = run_preflight(cfg_with(), tmp_path / "run", deep=True).get("resume_selfcheck")
    assert c.status == SKIP and not c.required
    assert not (tmp_path / "run" / "preflight" / "resume_check.json").exists(), "no record is written for a check that did not run"


def test_a_preflight_without_a_run_dir_writes_nothing(tmp_path, monkeypatch, no_gpu):
    monkeypatch.chdir(tmp_path)
    rep = run_preflight(cfg_with(), None)
    assert rep.ok and list(tmp_path.iterdir()) == []
    assert "run_dir" not in [c.name for c in rep.checks]


# ------------------------------------------------------------------------------------------------------------------ the data pre-audit
def test_the_preaudit_of_the_fixture_is_clean_and_self_consistent():
    rep = preaudit(cfg_with().data_config())
    st = rep["stats"]
    assert rep["passed"] and rep["issues"] == [] and rep["warnings"] == [] and rep["dataset_id"] == "synthetic"
    assert st["n_images"] == st["n_sequences"] * 8 == sum(st["images_per_split"].values()) and st["n_sequences"] == sum(st["sequences_per_split"].values())
    for split, per_class in rep["class_coverage"].items():
        assert sum(per_class.values()) == st["sequences_per_split"][split] and min(per_class.values()) > 0, f"every class is present in {split}"
    assert rep["split"]["unit"] == "sequence" and abs(sum(rep["split"]["fractions"].values()) - 1.0) < 1e-9
    assert rep["rights"]["raw_images_uploaded"] is False and rep["rights"]["derived_upload_reviewed"] is True
    assert json.loads(json.dumps(rep, allow_nan=False))


def test_the_partition_hash_depends_on_the_salt_and_on_nothing_else_that_is_incidental():
    a = preaudit(cfg_with().data_config())["partition_hash"]
    assert preaudit(cfg_with().data_config())["partition_hash"] == a
    assert preaudit(cfg_with(split_salt="another-salt").data_config())["partition_hash"] != a
    assert preaudit(cfg_with(num_workers=0).data_config() if False else cfg_with(device="cpu", num_gpus=1).data_config())["partition_hash"] == a, "runtime settings do not move the split"


@pytest.mark.parametrize("kw,issue,passed", [(dict(n_classes=1), "only 1 class(es)", False), (dict(frames=1), "single view", False)])
def test_the_preaudit_refuses_data_that_cannot_support_multi_view_classification(kw, issue, passed):
    rep = preaudit(cfg_with(**kw).data_config())
    assert rep["passed"] is passed and any(issue in i for i in rep["issues"])


def test_short_sequences_are_a_warning_not_a_refusal():
    rep = preaudit(cfg_with(frames=3).data_config())
    assert rep["passed"] and any("fewer than 4 views" in w and "active-perception" in w for w in rep["warnings"])


def test_a_tiny_dataset_is_refused_because_a_split_would_be_empty():
    rep = preaudit(cfg_with(seqs_per_class=1).data_config())
    assert not rep["passed"] and any("would be empty" in i or "no TRAIN sequence" in i for i in rep["issues"])


def test_the_preaudit_errors_are_data_audit_errors_with_a_reason(tmp_path):
    for kw, needle in ((dict(kind="co3d", data_root=""), "needs data_root"), (dict(kind="co3d", data_root="/definitely/not/here"), "does not exist"),
                       (dict(kind="feature_store", cache_root=str(tmp_path / "nothing"), class_names=["a", "b"]), "is not usable")):
        with pytest.raises(DataAuditError, match=needle):
            preaudit(cfg_with(**kw).data_config())
    with pytest.raises(ConfigError, match="sum to 1"):
        preaudit(cfg_with(frac_test=0.5).data_config())


def test_the_png_route_audits_through_its_generated_tree(tmp_path):
    rep = preaudit(cfg_with(kind="png", data_root="", encoder="random-projection", encoder_dim=32, encoder_image_size=56).data_config(), tmp_path)
    assert rep["passed"] and rep["stats"]["n_images"] > 0 and rep["kind"] == "png"


# ------------------------------------------------------------------------------------------------------------------ the benchmark
def _m(variant, world, amp, device, eps, peak=None):
    return Measurement(variant, world, amp, device, 256, 30, 10.0, 12.0, eps, peak, 1.0)


def test_the_recommendation_uses_ddp_only_when_it_measurably_wins():
    base = [_m("single_fp32", 1, False, "cuda", 1000.0, 3000.0), _m("single_amp", 1, True, "cuda", 1500.0, 2000.0)]
    win = bm.recommend(base + [_m("ddp2_amp", 2, True, "cuda", 2400.0)], 2)
    assert win["use"] == "ddp2_amp" and win["ddp_speedup_vs_best_single"] == pytest.approx(1.6) and "note" not in win
    lose = bm.recommend(base + [_m("ddp2_amp", 2, True, "cuda", 1800.0)], 2)
    assert lose["use"] == "single_amp" and lose["ddp_speedup_vs_best_single"] == pytest.approx(1.2) and "sharded feature extraction" in lose["note"]
    edge = bm.recommend(base + [_m("ddp2_amp", 2, True, "cuda", 1500.0 * bm.DDP_MIN_SPEEDUP)], 2)
    assert edge["use"] == "ddp2_amp", "the threshold is inclusive"
    assert win["amp"] is True and win["amp_speedup"] == pytest.approx(1.5)
    assert "1.3x" in win["rule"]


def test_amp_is_recommended_only_when_it_helps():
    slow = bm.recommend([_m("single_fp32", 1, False, "cuda", 1000.0), _m("single_amp", 1, True, "cuda", 1040.0)], 1)
    assert slow["amp"] is False and slow["use"] == "single_amp" and "no DDP variant was measured" in slow["note"], "best single device wins; 4% is not an AMP win"
    fast = bm.recommend([_m("single_fp32", 1, False, "cuda", 1000.0), _m("single_amp", 1, True, "cuda", 1050.0)], 1)
    assert fast["amp"] is True


def test_the_recommendation_reports_whether_the_model_fits_one_t4():
    fits = bm.recommend([_m("single_fp32", 1, False, "cuda", 1000.0, peak=1000.0)], 1)
    assert fits["fits_single_t4"] is True and fits["peak_mem_mib"] == 1000.0
    big = bm.recommend([_m("single_fp32", 1, False, "cuda", 1000.0, peak=15000.0)], 1)
    assert big["fits_single_t4"] is False, "15000 MiB leaves no headroom on a 15 GiB T4"
    assert bm.recommend([_m("single_fp32", 1, False, "cpu", 1000.0)], 0).get("fits_single_t4") is None
    assert bm.recommend([], 2)["use"] == "no measurement"


def test_a_cpu_benchmark_runs_both_workloads_and_makes_no_hours_estimate(no_gpu):
    for workload in bm.WORKLOADS:
        rep = bm.run_benchmark(workload, batch=16, steps=4, warmup=1)
        (m,) = rep["measurements"]
        assert m["variant"] == "single_fp32" and m["device"] == "cpu" and m["steps"] == 4 and m["examples_per_sec"] > 0 and m["final_loss"] == m["final_loss"]
        assert rep["recommendation"]["use"] == "single_fp32" and rep["devices"] == []
        caveats = " ".join(rep["caveats"])
        assert "no CUDA device" in caveats and "nothing here says anything about T4 speed" in caveats and "no wall-clock-hours estimate" in caveats
        assert json.loads(json.dumps(rep, allow_nan=False))


def test_the_benchmark_has_a_two_process_harness_check_on_cpu(no_gpu):
    rep = bm.run_benchmark("semantic_head", batch=16, steps=4, warmup=1, ddp_cpu_check=True)
    names = [m["variant"] for m in rep["measurements"]]
    assert names == ["single_fp32", "ddp2_cpu_harness_check"]
    assert rep["recommendation"]["use"] == "single_fp32", "the CPU harness check proves the launcher works; it is never a recommendation"


def test_the_benchmark_command_line_writes_its_report(tmp_path, capsys, no_gpu):
    out = tmp_path / "bench.json"
    assert bm.main(["--workload", "semantic_head", "--batch-size", "8", "--steps", "3", "--warmup", "1", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)
    with pytest.raises(ValueError, match="unknown workload"):
        bm.make_workload("nope", 4)
