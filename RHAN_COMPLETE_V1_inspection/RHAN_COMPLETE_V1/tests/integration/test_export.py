"""Export bundles and artifact verification on a finished smoke run.

What these tests establish: what an export includes, what it WITHHOLDS and says so (data rights first), that raw images can never leave, that every
kind of tampering with a bundle, an archive or a run directory is reported, and that the archive is byte-for-byte reproducible.  They say nothing about
the scientific content of the files: the fixture is synthetic and its scope is ``smoke``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from pipeline_support import truncate_from
from rhan.core.errors import IntegrityError
from rhan.core.hashing import sha256_file
from rhan.evaluation.blockers import BLOCKERS
from rhan.evaluation.collectors import evaluate_run, load_specs, write_reports
from rhan.orchestration import export as export_module
from rhan.orchestration.context import STAGE_ORDER, RunLayout
from rhan.orchestration.export import (EXPORT_NAME, MANIFEST_NAME, RULES, _archive, build_export, classify, verify_bundle, verify_run_dir, verify_target)
from rhan.storage.base import CATEGORIES, DatasetRights, UploadPolicy

DERIVED = ("feature_cache", "logits", "predictions", "checkpoint", "ledger")


def read_json(p: Path):
    return json.loads(Path(p).read_text())


@pytest.fixture
def as_dataset(monkeypatch):
    """Make the export see another dataset id WITHOUT editing the run (an edited audit.json would -- rightly -- fail the source audit)."""
    def apply(dataset_id: str) -> None:
        monkeypatch.setattr(export_module, "_dataset_id", lambda layout: dataset_id)
    return apply


def extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:                                                                           # older patch releases of 3.10/3.11 have no extraction filters
            tf.extractall(dest)


def manifest_lines(bundle: Path):
    return [ln for ln in (Path(bundle) / MANIFEST_NAME).read_text().splitlines() if ln.strip()]


def files_of(bundle: Path):
    return sorted(p.relative_to(bundle / "files").as_posix() for p in (bundle / "files").rglob("*") if p.is_file())


def run_files(run_dir: Path):
    return sorted(p.relative_to(run_dir).as_posix() for p in Path(run_dir).rglob("*") if p.is_file())


@pytest.fixture(scope="module")
def bundle_dir(smoke_run, tmp_path_factory):
    """One export of the shared (read-only) smoke run with the default policy; tests that change it copy it first."""
    out = tmp_path_factory.mktemp("export") / "bundle"
    build_export(smoke_run.dir, out)
    return out


@pytest.fixture
def bundle(bundle_dir, tmp_path):
    dst = tmp_path / "bundle"
    shutil.copytree(bundle_dir, dst)
    return dst


# ------------------------------------------------------------------------------------------------------------------ what a bundle contains
def test_default_export_of_a_synthetic_run_includes_every_artifact_category_but_not_training_state(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "b")
    assert set(r.included) == {"config", "metrics", "logs", "manifest", "feature_cache", "checkpoint", "logits", "ledger"}
    assert "raw_images" not in r.included
    assert set(r.withheld) == {"training-state"}, "synthetic data has reviewed rights: nothing but optimizer state may be withheld"
    assert r.withheld["training-state"]["files"] > 0 and "--include-training-state" in r.withheld["training-state"]["reason"]
    assert not any("/ckpt" in f for f in files_of(tmp_path / "b")), "resumable optimizer state is not an artifact"
    assert sum(r.included.values()) + 1 == r.n_files == len(manifest_lines(tmp_path / "b")), "every file but EXPORT.json is counted by category"
    assert r.manifest_sha256 == sha256_file(tmp_path / "b" / MANIFEST_NAME)
    assert r.archive is None


def test_every_run_file_is_either_exported_or_accounted_for(smoke_run, tmp_path):
    """No file may disappear silently: exported + withheld training state + the documented skips == everything in the run directory."""
    r = build_export(smoke_run.dir, tmp_path / "b")
    exported = set(files_of(tmp_path / "b"))
    in_run = set(run_files(smoke_run.dir))
    ckpt = {f for f in in_run if "/ckpt" in f}
    skipped = {f for f in in_run if f.startswith(("export/", "stages/_superseded/")) or "/_work/" in f or f.endswith(".tmp")}
    assert ckpt, "the smoke run has resumable state to withhold"
    assert in_run - exported == ckpt | skipped
    assert len(ckpt) == r.withheld["training-state"]["files"] and exported <= in_run, "nothing may be invented"


def test_training_state_is_included_only_when_asked(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "b", include_training_state=True)
    assert "training-state" not in r.withheld
    assert any("/ckpt" in f for f in files_of(tmp_path / "b"))
    assert verify_bundle(tmp_path / "b")["ok"]


def test_export_json_records_identity_scope_status_withholding_blockers_and_caveats(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "b")
    text = (tmp_path / "b" / EXPORT_NAME).read_text()
    meta = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite constant {c} in EXPORT.json"))
    run = read_json(smoke_run.dir / "RUN.json")
    assert meta["run"] == {"name": run["name"], "seed": run["seed"], "config_hash": run["config_hash"]}
    assert meta["dataset_id"] == "synthetic" and meta["scope"] == "smoke"
    assert meta["stages"] == {s: "DONE" for s in STAGE_ORDER}
    assert meta["included_by_category"] == dict(sorted(r.included.items()))
    assert meta["source_audit"] == {"ok": True, "checked": meta["source_audit"]["checked"], "issues": []} and meta["source_audit"]["checked"] > 20
    assert meta["withheld"]["training-state"]["files"] == r.withheld["training-state"]["files"]
    assert meta["open_blockers"] == dict(BLOCKERS) and "B-001" in meta["open_blockers"] and "B-009" in meta["open_blockers"]
    caveats = " ".join(meta["caveats"])
    assert "UNVALIDATED" in caveats and "smoke" in caveats and "counts_as_evidence" in caveats and "BLOCKERS.md" in caveats
    assert meta["upload_policy"]["allow_unreviewed"] is False
    assert meta["upload_policy"]["dataset_rights"]["synthetic"]["allow_derived_upload"] is True
    assert meta["upload_policy"]["dataset_rights"]["co3d"]["allow_derived_upload"] is True, "B-004 resolved: co3d derived uploads now allowed (non-commercial, attribution)"
    assert meta["upload_policy"]["dataset_rights"]["mvimgnet"]["allow_derived_upload"] is None, "an unreviewed dataset must be recorded as UNREVIEWED, not as allowed"
    assert text == json.dumps(meta, indent=2, sort_keys=True, allow_nan=False), "canonical serialisation: the same facts give the same bytes"


def test_export_json_states_the_exact_number_of_files(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "b")
    meta = read_json(tmp_path / "b" / EXPORT_NAME)
    assert meta["n_files"] == len(files_of(tmp_path / "b")) == r.n_files - 1, "n_files counts the artifacts; the manifest lists them plus EXPORT.json"


def test_manifest_is_sha256sum_format_sorted_and_accepted_by_sha256sum(bundle_dir):
    lines = manifest_lines(bundle_dir)
    assert all(re.fullmatch(r"[0-9a-f]{64}  \S.*", ln) for ln in lines)
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert paths == sorted(paths) and len(set(paths)) == len(paths)
    assert EXPORT_NAME in paths and MANIFEST_NAME not in paths, "the manifest cannot contain its own hash"
    assert all(p == EXPORT_NAME or p.startswith("files/") for p in paths)
    if shutil.which("sha256sum"):
        done = subprocess.run(["sha256sum", "-c", "--quiet", MANIFEST_NAME], cwd=bundle_dir, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr


def test_a_fresh_bundle_verifies(bundle_dir):
    v = verify_bundle(bundle_dir)
    assert v["ok"] and v["kind"] == "bundle" and v["issues"] == [] and v["checked"] == len(manifest_lines(bundle_dir))
    assert verify_target(bundle_dir) == v


def test_category_selection_withholds_the_rest_with_a_reason(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "b", categories=["manifest", "config"])
    assert set(r.included) == {"manifest", "config"}
    for cat in ("metrics", "logs", "feature_cache", "checkpoint", "logits", "ledger"):
        assert "not selected" in r.withheld[cat]["reason"], cat
    assert verify_bundle(tmp_path / "b")["ok"]


def test_the_export_refuses_what_it_should_refuse(smoke_run, tmp_path):
    with pytest.raises(IntegrityError, match="unknown export categories"):
        build_export(smoke_run.dir, tmp_path / "x", categories=["metrics", "everything"])
    assert not (tmp_path / "x").exists(), "a refused export leaves nothing behind"
    with pytest.raises(IntegrityError, match="not a run directory"):
        build_export(tmp_path, tmp_path / "y")
    full = tmp_path / "full"
    full.mkdir()
    (full / "something").write_text("x")
    with pytest.raises(IntegrityError, match="already exists and is not empty"):
        build_export(smoke_run.dir, full)
    assert (full / "something").read_text() == "x"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert build_export(smoke_run.dir, empty).n_files > 0, "an existing EMPTY directory is fine"


def test_superseded_work_temporary_and_earlier_export_files_are_never_exported_or_counted(smoke_copy, tmp_path):
    root = smoke_copy.dir
    junk = ["stages/_superseded/S3_reliability-20260101/calibrator.json", "stages/S1_semantic_head/_work/scratch.npy", "stages/S1_semantic_head/x.tmp",
            "stages/S1_semantic_head/y.tmp.123", "stages/S1_semantic_head/__pycache__/z.pyc", "export/old-bundle/EXPORT.json"]
    for rel in junk:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("junk")
    r = build_export(root, tmp_path / "b")
    got = files_of(tmp_path / "b")
    assert not [j for j in junk if j in got]
    assert set(r.withheld) == {"training-state"}, "skipped scratch files are not 'withheld data': they are not artifacts at all"


def test_gate_reports_evaluation_and_vault_files_travel_as_reports_and_the_summary_is_recorded(smoke_copy, tmp_path):
    layout = RunLayout(smoke_copy.dir)
    specs = load_specs(None)
    reports, inputs = evaluate_run(layout, specs)
    write_reports(layout, reports, inputs, specs)
    (smoke_copy.dir / "evaluation" / "dev").mkdir(parents=True)
    (smoke_copy.dir / "evaluation" / "dev" / "system_eval.json").write_text("{}")
    (smoke_copy.dir / "vault").mkdir()
    (smoke_copy.dir / "vault" / "ledger.jsonl").write_text("")
    r = build_export(smoke_copy.dir, tmp_path / "b")
    got = files_of(tmp_path / "b")
    assert r.included["report"] >= 4
    assert "gates/SUMMARY.json" in got and "evaluation/dev/system_eval.json" in got and "vault/ledger.jsonl" in got
    meta = read_json(tmp_path / "b" / EXPORT_NAME)
    gs = meta["gate_summary"]
    assert set(gs["statuses"]) == set(specs), "the bundle states every gate's status, not only the ones that passed"
    assert gs["scope"] == "smoke" and gs["statuses"]["G10"] == "BLOCKED", "a smoke bundle must say it is smoke, and the blocked gates must be listed as blocked"
    assert verify_bundle(tmp_path / "b")["ok"]


def test_a_partly_finished_run_exports_with_the_unfinished_stages_marked(smoke_copy, tmp_path):
    truncate_from(smoke_copy.dir, "S5")
    r = build_export(smoke_copy.dir, tmp_path / "b")
    meta = read_json(tmp_path / "b" / EXPORT_NAME)
    assert [meta["stages"][s] for s in STAGE_ORDER[:5]] == ["DONE"] * 5
    assert all(meta["stages"][s] != "DONE" for s in STAGE_ORDER[5:])
    assert not any(f.startswith("stages/S5") for f in files_of(tmp_path / "b"))
    assert r.n_files > 10 and verify_bundle(tmp_path / "b")["ok"]


# ------------------------------------------------------------------------------------------------------------------ classification
@pytest.mark.parametrize("rel,category", [
    ("RUN.json", "config"), ("run_config.json", "config"), ("stages/S3_reliability/stage_config.json", "config"),
    ("stages/S3_reliability/manifest.json", "manifest"), ("stages/S3_reliability/log.jsonl", "logs"),
    ("stages/S0_features/viewdata/viewdata.npz", "feature_cache"), ("stages/S2_object_representation/boxes.npy", "feature_cache"),
    ("stages/S1_semantic_head/logits_all.npy", "logits"), ("stages/S5_world_passive/predictions.json", "predictions"),
    ("stages/S1_semantic_head/head.pt", "checkpoint"), ("stages/S5_world_passive/world/ens_member0.pt", "checkpoint"),
    ("stages/S3_reliability/calibrator.json", "checkpoint"), ("stages/S3_reliability/dependence.json", "checkpoint"),
    ("stages/S4_evidence/demo/seq_0_1.ledger.jsonl", "ledger"), ("stages/S8_controller/cee_log.jsonl", "ledger"),
    ("stages/S3_reliability/ensemble.json", "metrics"), ("stages/S0_features/audit.json", "metrics"),
    ("gates/G1.json", "report"), ("evaluation/dev/system_eval.json", "report"), ("evaluation/test/x/y.json", "report"), ("vault/ledger.jsonl", "report"),
    ("preflight/report.json", "report"), ("audit/preaudit.json", "report"),
])
def test_classification_of_known_artifacts(rel, category):
    assert classify(rel)[0] == category


@pytest.mark.parametrize("rel", ["stages/S0_features/a.jpg", "stages/S0_features/IMG_0001.JPG", "x/y/z.jpeg", "x/Z.JpEg", "frame.png", "FRAME.PNG", "stages/S0/b.webp", "q.bmp",
                                 "a.tif", "a.TIFF", "anim.gif", "photo.HEIC", "depth.exr", "clip.mp4", "clip.MOV", "clip.webm"])
def test_image_and_video_files_are_always_raw_images_whatever_the_case_of_the_extension(rel):
    assert classify(rel)[0] == "raw_images"


def test_a_file_that_matches_no_rule_is_treated_as_the_strictest_derived_category():
    cat, rule = classify("stages/S4_evidence/mystery.bin")
    assert cat == "checkpoint" and cat in UploadPolicy.default().derived_categories and "strictest" in rule
    assert classify("somewhere/else/entirely.bin")[0] == "checkpoint"


def test_every_rule_names_a_known_category_and_the_catch_alls_come_last():
    assert {c for _p, c in RULES} <= set(CATEGORIES)
    pats = [p for p, _c in RULES]
    assert pats.index("stages/*/*.json") > pats.index("stages/*/calibrator.json"), "specific derived rules must precede the generic metrics rule"
    assert pats.index("stages/*/*.jsonl") > pats.index("stages/*/log.jsonl")


# ------------------------------------------------------------------------------------------------------------------ data rights
def test_derived_artifacts_of_an_unreviewed_dataset_are_withheld_and_the_reason_says_so(smoke_run, as_dataset, tmp_path):
    as_dataset("mvimgnet")
    r = build_export(smoke_run.dir, tmp_path / "b")
    for cat in ("feature_cache", "logits", "checkpoint", "ledger"):
        assert cat not in r.included, cat
        assert "data-rights review missing" in r.withheld[cat]["reason"] and "'mvimgnet'" in r.withheld[cat]["reason"], cat
        assert r.withheld[cat]["files"] > 0
    assert set(r.included) == {"config", "metrics", "logs", "manifest"}, "only non-derived categories travel"
    got = files_of(tmp_path / "b")
    assert not [f for f in got if f.endswith((".npy", ".npz", ".pt"))] and not [f for f in got if f.endswith(".ledger.jsonl")]
    meta = read_json(tmp_path / "b" / EXPORT_NAME)
    assert meta["dataset_id"] == "mvimgnet" and set(meta["withheld"]) >= {"feature_cache", "logits", "checkpoint", "ledger"}
    assert verify_bundle(tmp_path / "b")["ok"], "a bundle with withheld categories is still a consistent bundle"


def test_an_unknown_dataset_is_treated_like_an_unreviewed_one(smoke_run, as_dataset, tmp_path):
    as_dataset("a-dataset-nobody-reviewed")
    r = build_export(smoke_run.dir, tmp_path / "b")
    assert {"feature_cache", "logits", "checkpoint", "ledger"} <= set(r.withheld)
    assert "'a-dataset-nobody-reviewed'" in r.withheld["checkpoint"]["reason"]


def test_the_dataset_id_comes_from_the_audit_and_is_unknown_when_the_audit_does_not_say(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    audit = layout.stage_dir("S0") / "audit.json"
    original = read_json(audit)
    assert export_module._dataset_id(layout) == "synthetic"
    a = json.loads(json.dumps(original))
    a["rights"].pop("dataset_id")
    audit.write_text(json.dumps(a))
    assert export_module._dataset_id(layout) == "synthetic", "falls back to the source description"
    a["source"].pop("dataset_id")
    audit.write_text(json.dumps(a))
    assert export_module._dataset_id(layout) == "unknown"
    audit.unlink()
    assert export_module._dataset_id(layout) == "unknown", "no audit: nobody has reviewed anything, so the strictest policy applies"
    assert not UploadPolicy.default().rights.get("unknown"), "'unknown' has no reviewed rights in the default policy"


def test_the_unreviewed_override_exports_derived_artifacts_and_records_that_it_was_used(smoke_run, as_dataset, tmp_path):
    as_dataset("co3d")
    r = build_export(smoke_run.dir, tmp_path / "b", allow_unreviewed=True)
    assert set(r.included) >= {"feature_cache", "logits", "checkpoint", "ledger"} and set(r.withheld) == {"training-state"}
    assert read_json(tmp_path / "b" / EXPORT_NAME)["upload_policy"]["allow_unreviewed"] is True, "the bundle must say the override was used"


def test_a_reviewed_grant_exports_without_any_override(smoke_run, as_dataset, tmp_path):
    as_dataset("co3d")
    pol = UploadPolicy({"co3d": DatasetRights("co3d", "my reviewed terms", True)})
    r = build_export(smoke_run.dir, tmp_path / "b", policy=pol)
    assert set(r.included) >= {"feature_cache", "logits", "checkpoint", "ledger"} and set(r.withheld) == {"training-state"}
    meta = read_json(tmp_path / "b" / EXPORT_NAME)
    assert meta["upload_policy"]["allow_unreviewed"] is False and meta["upload_policy"]["dataset_rights"]["co3d"]["licence"] == "my reviewed terms"


def test_an_explicit_refusal_is_not_overridden_by_allow_unreviewed(smoke_run, as_dataset, tmp_path):
    as_dataset("co3d")
    pol = UploadPolicy({"co3d": DatasetRights("co3d", "CC BY-NC 4.0, no redistribution of derivatives", False)})
    r = build_export(smoke_run.dir, tmp_path / "b", policy=pol, allow_unreviewed=True)
    for cat in ("feature_cache", "logits", "checkpoint", "ledger"):
        assert cat in r.withheld and "does not allow uploading" in r.withheld[cat]["reason"], cat
    assert set(r.included) == {"config", "metrics", "logs", "manifest"}
    assert read_json(tmp_path / "b" / EXPORT_NAME)["upload_policy"]["dataset_rights"]["co3d"]["allow_derived_upload"] is False


def test_an_explicit_refusal_also_withholds_when_the_derived_categories_are_asked_for_by_name(smoke_run, as_dataset, tmp_path):
    as_dataset("co3d")
    pol = UploadPolicy({"co3d": DatasetRights("co3d", "no", False)})
    r = build_export(smoke_run.dir, tmp_path / "b", policy=pol, categories=["checkpoint", "logits", "feature_cache", "metrics"], allow_unreviewed=True)
    assert set(r.included) == {"metrics"}


def test_raw_images_never_leave_whatever_the_rights_or_the_overrides_say(smoke_copy, as_dataset, tmp_path):
    imgs = ["stages/S0_features/frame_0001.jpg", "stages/S0_features/viewdata/frame_0002.PNG", "stages/S2_object_representation/mask.webp", "stages/S9_integrated/clip.MP4"]
    for rel in imgs:
        (smoke_copy.dir / rel).write_bytes(b"not really an image, but it has the extension of one")
    for dataset in ("synthetic", "co3d"):
        as_dataset(dataset)
        pol = UploadPolicy({dataset: DatasetRights(dataset, "fully reviewed, derivatives allowed", True, allow_raw_redistribution=True)})
        out = tmp_path / f"b_{dataset}"
        r = build_export(smoke_copy.dir, out, policy=pol, allow_unreviewed=True, categories=list(CATEGORIES))
        assert "raw_images" not in r.included
        assert r.withheld["raw_images"]["files"] == len(imgs) and "never uploaded" in r.withheld["raw_images"]["reason"]
        assert not [f for f in files_of(out) if f.lower().endswith((".jpg", ".png", ".webp", ".mp4"))]
        assert "raw_images" in read_json(out / EXPORT_NAME)["withheld"]
        assert not any((out / "files" / rel).exists() for rel in imgs)
        assert verify_bundle(out)["ok"]


def test_the_export_itself_refuses_raw_images_even_if_the_upload_policy_were_permissive(smoke_copy, monkeypatch, tmp_path):
    """Two independent layers: the policy refuses the category, and the exporter classifies image files itself.  Disable the first, the second must hold."""
    (smoke_copy.dir / "stages" / "S0_features" / "frame.jpg").write_bytes(b"x")
    monkeypatch.setattr(UploadPolicy, "check", lambda self, category, dataset_ids=(): None)
    r = build_export(smoke_copy.dir, tmp_path / "b", categories=list(CATEGORIES))
    assert "raw_images" not in r.included and r.withheld["raw_images"]["files"] == 1
    assert "stages/S0_features/frame.jpg" not in files_of(tmp_path / "b")


def test_symbolic_links_are_never_followed_or_exported(smoke_copy, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("outside the run directory")
    (smoke_copy.dir / "stages" / "S0_features" / "innocent.json").symlink_to(secret)
    (smoke_copy.dir / "stages" / "S0_features" / "linked_dir").symlink_to(tmp_path, target_is_directory=True)
    r = build_export(smoke_copy.dir, tmp_path / "b")
    assert r.withheld["symlinks"]["files"] == 2 and "never followed" in r.withheld["symlinks"]["reason"]
    assert not [f for f in files_of(tmp_path / "b") if "innocent" in f or "linked_dir" in f or "secret" in f]
    assert "outside the run directory" not in "".join(p.read_text() for p in (tmp_path / "b" / "files").rglob("*.json"))


def test_an_earlier_export_inside_the_run_directory_is_not_exported_again(smoke_copy, tmp_path):
    first = smoke_copy.dir / "somewhere" / "bundle1"                                      # NOT under export/: only its MANIFEST marks it as a bundle
    build_export(smoke_copy.dir, first)
    second = tmp_path / "bundle2"
    r = build_export(smoke_copy.dir, second)
    assert not [f for f in files_of(second) if f.startswith("somewhere/")], "bundles must not nest"
    assert r.n_files == len(manifest_lines(first)), "the same run gives the same bundle whether or not an earlier export sits inside it"
    assert verify_bundle(second)["ok"] and verify_bundle(first)["ok"]
    assert files_of(second) == files_of(first)


def test_the_withheld_report_adds_up(smoke_run, as_dataset, tmp_path):
    """files and bytes per withheld category match the run directory, so the report cannot hide or inflate anything."""
    as_dataset("mvimgnet")
    r = build_export(smoke_run.dir, tmp_path / "b")
    exported = set(files_of(tmp_path / "b"))
    checked = 0
    for cat, w in r.withheld.items():
        members = [f for f in run_files(smoke_run.dir) if f not in exported and "/ckpt" not in f and not f.startswith(("export/", "stages/_superseded/")) and "/_work/" not in f
                   and classify(f)[0] == cat] if cat != "training-state" else [f for f in run_files(smoke_run.dir) if "/ckpt" in f]
        assert w["files"] == len(members) > 0, cat
        assert w["bytes"] == sum((smoke_run.dir / f).stat().st_size for f in members), cat
        checked += 1
    assert checked == 5, sorted(r.withheld)


# ------------------------------------------------------------------------------------------------------------------ tamper detection
def test_a_modified_file_is_reported(bundle):
    victim = bundle / "files" / "stages" / "S3_reliability" / "calibrator.json"
    victim.write_text(victim.read_text() + " ")
    v = verify_bundle(bundle)
    assert not v["ok"] and v["issues"] == ["hash mismatch: files/stages/S3_reliability/calibrator.json"]


def test_a_missing_file_is_reported(bundle):
    (bundle / "files" / "stages" / "S3_reliability" / "calibrator.json").unlink()
    v = verify_bundle(bundle)
    assert not v["ok"] and v["issues"] == ["missing: files/stages/S3_reliability/calibrator.json"]


def test_a_file_the_manifest_does_not_know_is_reported_unless_extras_are_allowed(bundle):
    (bundle / "files" / "smuggled.bin").write_bytes(b"not in the manifest")
    v = verify_bundle(bundle)
    assert not v["ok"] and v["issues"] == ["not in manifest: files/smuggled.bin"]
    assert verify_bundle(bundle, allow_extra=True)["ok"]


def test_the_export_description_cannot_be_edited_unnoticed(bundle):
    meta = read_json(bundle / EXPORT_NAME)
    meta["withheld"] = {}
    meta["scope"] = "final-test"
    (bundle / EXPORT_NAME).write_text(json.dumps(meta, indent=2, sort_keys=True))
    v = verify_bundle(bundle)
    assert not v["ok"] and v["issues"] == [f"hash mismatch: {EXPORT_NAME}"]


def test_a_missing_or_garbled_manifest_is_reported(bundle):
    mp = bundle / MANIFEST_NAME
    good = mp.read_text()
    mp.write_text(good + "just-one-field-no-two-space-separator\n")
    v = verify_bundle(bundle)
    assert not v["ok"] and any("malformed manifest line" in i for i in v["issues"])
    mp.unlink()
    v = verify_bundle(bundle)
    assert not v["ok"] and v["checked"] == 0 and MANIFEST_NAME in v["issues"][0]


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/hostname", "files/../../outside.txt", "files\\..\\x"])
def test_a_manifest_cannot_point_outside_the_bundle(bundle, path):
    mp = bundle / MANIFEST_NAME
    mp.write_text(mp.read_text() + f"{'0' * 64}  {path}\n")
    v = verify_bundle(bundle)
    assert not v["ok"] and any("unsafe path" in i for i in v["issues"]) and not any(i.startswith(("missing", "hash mismatch")) for i in v["issues"])


def test_a_duplicated_manifest_entry_is_reported(bundle):
    mp = bundle / MANIFEST_NAME
    first = manifest_lines(bundle)[0]
    mp.write_text(mp.read_text() + first + "\n")
    v = verify_bundle(bundle)
    assert not v["ok"] and any("duplicate manifest entry" in i for i in v["issues"])


def test_a_self_consistent_forgery_is_caught_only_by_the_hash_recorded_outside_the_bundle(smoke_run, tmp_path):
    """The manifest vouches for its own bundle only.  Someone who edits a file and its manifest line passes the internal check; the externally
    recorded hash of the manifest (printed by `export`) is what exposes it.  This test pins that limitation and its remedy."""
    r = build_export(smoke_run.dir, tmp_path / "b")
    victim = tmp_path / "b" / "files" / "stages" / "S3_reliability" / "calibrator.json"
    victim.write_text(victim.read_text() + "\n")
    rel = victim.relative_to(tmp_path / "b").as_posix()
    mp = tmp_path / "b" / MANIFEST_NAME
    mp.write_text("".join((f"{sha256_file(victim)}  {rel}\n" if ln.endswith(f"  {rel}") else ln + "\n") for ln in manifest_lines(tmp_path / "b")))
    assert verify_bundle(tmp_path / "b")["ok"], "internally consistent (this is the documented limitation of a self-attesting manifest)"
    ext = verify_bundle(tmp_path / "b", expect_manifest_sha256=r.manifest_sha256)
    assert not ext["ok"] and "expected hash" in ext["issues"][0]


def test_the_externally_recorded_hash_accepts_the_untouched_bundle_and_ignores_case_and_whitespace(bundle_dir):
    h = sha256_file(bundle_dir / MANIFEST_NAME)
    assert verify_bundle(bundle_dir, expect_manifest_sha256=h)["ok"]
    assert verify_bundle(bundle_dir, expect_manifest_sha256=f"  {h.upper()}\n")["ok"]
    assert not verify_bundle(bundle_dir, expect_manifest_sha256="0" * 64)["ok"]


# ------------------------------------------------------------------------------------------------------------------ archive
def test_the_archive_is_reproducible_across_directories_umasks_and_file_times(smoke_run, tmp_path):
    hashes = []
    old = os.umask(0o022)
    try:
        for i, mask in enumerate((0o022, 0o077, 0o002)):
            os.umask(mask)
            parent = tmp_path / f"p{i}"
            parent.mkdir()
            out = parent / "bundle"
            build_export(smoke_run.dir, out)
            for p in out.rglob("*"):
                os.utime(p, (1_000_000 * (i + 1), 1_000_000 * (i + 1)))                  # different times in every build: they must not reach the archive
            hashes.append(sha256_file(_archive(out)))
        os.umask(0o027)
        public = build_export(smoke_run.dir, tmp_path / "p9" / "bundle", archive=True)       # the public entry point gives the same bytes
        hashes.append(sha256_file(public.archive))
    finally:
        os.umask(old)
    assert len(set(hashes)) == 1, "the same run exported again must give the same archive bytes"
    assert public.archive.name == "bundle.tar.gz" and Path(str(public.archive) + ".sha256").read_text() == f"{hashes[0]}  bundle.tar.gz\n"


def test_the_archive_has_normalised_members_and_extracts_to_a_bundle_that_verifies(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "bundle", archive=True)
    with tarfile.open(r.archive) as tf:
        members = tf.getmembers()
    names = [m.name for m in members]
    assert names == sorted(names) and all(n == "bundle" or n.startswith("bundle/") for n in names)
    assert {m.mtime for m in members} == {0} and {m.uid for m in members} == {0} and {m.gid for m in members} == {0}
    assert {m.uname for m in members} == {""} and {m.gname for m in members} == {""}
    assert {m.mode for m in members if m.isfile()} == {0o644} and {m.mode for m in members if m.isdir()} == {0o755}
    assert not [m for m in members if m.issym() or m.islnk() or m.isdev()]
    assert sum(m.isfile() for m in members) == r.n_files + 1, "every file of the bundle (the manifest included) and nothing else"
    dest = tmp_path / "unpacked"
    dest.mkdir()
    extract(r.archive, dest)
    assert verify_bundle(dest / "bundle")["ok"]
    assert sha256_file(dest / "bundle" / MANIFEST_NAME) == r.manifest_sha256


def test_archive_verification_detects_corruption_a_missing_sidecar_and_a_wrong_expected_hash(smoke_run, tmp_path):
    r = build_export(smoke_run.dir, tmp_path / "bundle", archive=True)
    assert verify_target(r.archive) == {"ok": True, "kind": "archive", "issues": [], "checked": 1}
    assert verify_target(r.archive, expect_manifest_sha256=sha256_file(r.archive))["ok"]
    wrong = verify_target(r.archive, expect_manifest_sha256="f" * 64)
    assert not wrong["ok"] and "expected sha256" in wrong["issues"][0]
    side = Path(str(r.archive) + ".sha256")
    side.write_text("")
    assert not verify_target(r.archive)["ok"] and "empty" in verify_target(r.archive)["issues"][0]
    side.unlink()
    assert not verify_target(r.archive)["ok"] and "not found" in verify_target(r.archive)["issues"][0]
    side.write_text(f"{sha256_file(r.archive)}  {r.archive.name}\n")
    blob = bytearray(r.archive.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    r.archive.write_bytes(bytes(blob))
    bad = verify_target(r.archive)
    assert not bad["ok"] and bad["issues"] == [f"hash mismatch: {r.archive.name}"]


# ------------------------------------------------------------------------------------------------------------------ verify_target / run directory
def test_verify_target_dispatches_on_what_it_is_given(smoke_run, bundle_dir, tmp_path):
    assert verify_target(bundle_dir)["kind"] == "bundle"
    run = verify_target(smoke_run.dir)
    assert run["kind"] == "run" and run["ok"] and run["checked"] > 0 and set(run["stages"]) == set(STAGE_ORDER)
    nothing = verify_target(tmp_path)
    assert not nothing["ok"] and nothing["kind"] == "unknown" and "neither an export bundle" in nothing["issues"][0]
    assert not verify_target(tmp_path / "does-not-exist")["ok"]


def test_run_directory_audit_reports_every_kind_of_edit(smoke_copy):
    d = smoke_copy.dir
    layout = RunLayout(d)
    assert verify_run_dir(d)["ok"]
    # 1. a stage output edited after it was written
    out = layout.stage_dir("S3") / "calibrator.json"
    original = out.read_text()
    out.write_text(original + " ")
    v = verify_run_dir(d)
    assert not v["ok"] and any(i.startswith("S3:") and "calibrator.json" in i for i in v["issues"])
    out.write_text(original)
    assert verify_run_dir(d)["ok"]
    # 2. the metrics of a manifest edited (outputs untouched): the evidence digest catches what the output hashes cannot
    m = layout.load_manifest("S3")
    m["metrics"]["certificate_outcomes"]["calibration"]["passed"] = True
    layout.manifest_path("S3").write_text(json.dumps(m))
    v = verify_run_dir(d)
    assert not v["ok"] and any("S3" in i and "evidence digest mismatch" in i for i in v["issues"])
    assert not layout.evidence_intact("S3")
    m["metrics"]["certificate_outcomes"]["calibration"]["passed"] = False
    layout.manifest_path("S3").write_text(json.dumps(m))
    assert verify_run_dir(d)["ok"]
    # 3. a stage configuration edited after the stage ran
    sc = layout.stage_dir("S4") / "stage_config.json"
    cfg = read_json(sc)
    cfg["n_boot"] = cfg["n_boot"] + 1
    sc.write_text(json.dumps(cfg))
    v = verify_run_dir(d)
    assert not v["ok"] and any("S4" in i and "stage_config.json differs from run_config.json" in i for i in v["issues"])


def test_run_directory_audit_reports_a_changed_run_identity_and_missing_files(smoke_copy):
    d = smoke_copy.dir
    rc = read_json(d / "run_config.json")
    rc["seed"] = rc["seed"] + 1
    (d / "run_config.json").write_text(json.dumps(rc))
    v = verify_run_dir(d)
    assert not v["ok"] and any("does not match the identity recorded in RUN.json" in i for i in v["issues"])
    (d / "run_config.json").unlink()
    v = verify_run_dir(d)
    assert not v["ok"] and "run_config.json missing" in v["issues"]
    (d / "RUN.json").unlink()
    v = verify_run_dir(d)
    assert not v["ok"] and v["issues"] == ["RUN.json missing"]


def test_run_directory_audit_reports_a_missing_stage_config_and_stale_stages(smoke_copy):
    d = smoke_copy.dir
    layout = RunLayout(d)
    cfg_path = layout.stage_dir("S2") / "stage_config.json"
    original = cfg_path.read_text()
    cfg_path.unlink()
    v = verify_run_dir(d)
    assert not v["ok"] and any("S2: stage_config.json missing" in i for i in v["issues"])
    cfg_path.write_text(original)
    assert verify_run_dir(d)["ok"]
    shutil.rmtree(layout.stage_dir("S0"))                                              # S1.. were produced from an S0 that no longer exists
    v = verify_run_dir(d)
    stale = {i.split(":")[0] for i in v["issues"] if "STALE" in i}
    assert stale == {"S1", "S2", "S3", "S4", "S5", "S7", "S8", "S9"}, "everything downstream of S0 is stale; S6 has no inputs and is not"
    assert layout.status("S6").value == "DONE"


# ------------------------------------------------------------------------------------------------------------------ the source audit gates the export
def test_a_run_that_fails_its_audit_is_not_exported_unless_forced_and_the_bundle_records_the_failure(smoke_copy, tmp_path):
    """A bundle gets a valid MANIFEST whatever it contains, so the export refuses to launder a run whose files were changed after the fact."""
    victim = RunLayout(smoke_copy.dir).stage_dir("S3") / "calibrator.json"
    victim.write_text(victim.read_text() + " ")
    assert not verify_run_dir(smoke_copy.dir)["ok"]
    with pytest.raises(IntegrityError, match="fails its own audit"):
        build_export(smoke_copy.dir, tmp_path / "b")
    assert not (tmp_path / "b").exists(), "a refused export leaves nothing behind"
    r = build_export(smoke_copy.dir, tmp_path / "b", allow_failed_audit=True)
    audit = read_json(tmp_path / "b" / EXPORT_NAME)["source_audit"]
    assert audit["ok"] is False and any("calibrator.json" in i for i in audit["issues"]), "the bundle itself says its source failed the audit"
    assert verify_bundle(tmp_path / "b")["ok"], "the bundle is consistent with itself: only the recorded audit result tells the reader that its source was not"
    assert sha256_file(tmp_path / "b" / "files" / "stages" / "S3_reliability" / "calibrator.json") != RunLayout(smoke_copy.dir).load_manifest("S3")["outputs"]["calibrator.json"]
    assert r.n_files > 10


def test_a_stale_run_and_a_run_with_edited_evidence_are_refused_too(smoke_copy, tmp_path):
    layout = RunLayout(smoke_copy.dir)
    m = layout.load_manifest("S4")
    m["metrics"] = {**m["metrics"], "invented": 1.0}
    layout.manifest_path("S4").write_text(json.dumps(m))
    with pytest.raises(IntegrityError, match="evidence digest mismatch"):
        build_export(smoke_copy.dir, tmp_path / "b")
    layout.manifest_path("S4").write_text(json.dumps({**m, "metrics": {k: v for k, v in m["metrics"].items() if k != "invented"}}))
    assert build_export(smoke_copy.dir, tmp_path / "b").n_files > 10, "restoring the evidence restores the export"
    shutil.rmtree(layout.stage_dir("S1"))
    with pytest.raises(IntegrityError, match="STALE"):
        build_export(smoke_copy.dir, tmp_path / "c")
