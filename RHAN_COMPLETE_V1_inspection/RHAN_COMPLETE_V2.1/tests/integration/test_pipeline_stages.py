"""The complete pipeline S0-S9 on the smoke fixture, as the orchestrator sees it.

What these tests establish (and what they do not): that every stage runs, records an honest manifest, can be paused and resumed to the IDENTICAL result,
refuses to mix runs, detects tampering and staleness, and never words its own output as validated.  They say nothing about scientific validity: the fixture is
synthetic and the scope is ``smoke`` throughout.
"""
from __future__ import annotations

import json
import math

import pytest

from pipeline_support import StopAfter, manifests, overclaims, truncate_from
from rhan.core.errors import IntegrityError, ResumeError, StageBlocked
from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import STAGE_ORDER, RunLayout, StageStatus
from rhan.orchestration.export import verify_run_dir
from rhan.orchestration.reader import RunReader
from rhan.orchestration.runner import EXIT_BLOCKED, PipelineRunner
from rhan.training.session import EXIT_PAUSED


# ------------------------------------------------------------------------------------------------------------------ the finished run
def test_all_ten_stages_finish_in_smoke_scope(smoke_run):
    assert [r.stage_id for r in smoke_run.results] == list(STAGE_ORDER)
    assert all(r.status == StageStatus.DONE and r.exit_code == 0 for r in smoke_run.results)
    layout = RunLayout(smoke_run.dir)
    assert layout.summary() == {s: "DONE" for s in STAGE_ORDER}
    assert {m["scope"] for m in manifests(smoke_run.dir).values()} == {"smoke"}


def test_manifests_pin_identity_inputs_and_outputs(smoke_run):
    layout, runner = RunLayout(smoke_run.dir), PipelineRunner(smoke_run.dir, smoke_run.cfg)
    s0 = layout.load_manifest("S0")
    for sid, m in manifests(smoke_run.dir).items():
        assert m["stage_id"] == sid and m["status"] == "DONE" and m["seed"] == smoke_run.cfg.seed
        assert m["config_hash"] == smoke_run.cfg.stage_config(sid).identity_hash()
        assert set(m["inputs"]) == set(runner.requires(sid)), sid
        assert all(m["inputs"][up] == layout.digest_of(up) for up in m["inputs"]), sid          # each input is pinned to the upstream result it consumed
        assert m["outputs"] and "manifest.json" not in m["outputs"] and "log.jsonl" not in m["outputs"], sid
        assert not any(rel.startswith(("ckpt", "_work")) or "/ckpt" in rel for rel in m["outputs"]), f"{sid}: resumable state is not part of the result identity"
        assert m["versions"]["rhan"], sid
        if "S0" in m["inputs"] or sid == "S0":
            assert m["data_hash"] == s0["data_hash"], sid                                      # every stage that reads data names the data it read
        else:
            assert sid == "S6" and m["inputs"] == {} and "data_hash" not in m                   # the simulator-only stage consumes no dataset at all


def test_run_directory_audit_is_clean(smoke_run):
    r = PipelineRunner(smoke_run.dir, smoke_run.cfg).verify()
    assert r["ok"], r["issues"]
    assert r["files_checked"] > 40
    a = verify_run_dir(smoke_run.dir)
    assert a["ok"], a["issues"]
    assert a["checked"] == r["files_checked"]


def test_every_recorded_invariant_holds(smoke_run):
    bad = {sid: {k: v for k, v in (m.get("invariants") or {}).items() if v is not True} for sid, m in manifests(smoke_run.dir).items()}
    assert not any(bad.values()), bad
    names = {sid: set(m["invariants"]) for sid, m in manifests(smoke_run.dir).items()}
    # the load-bearing ones are actually measured, not merely absent
    assert "gt_masks_absent_from_production" in names["S2"] and "no_calibrated_claim_without_certificate" in names["S3"]
    assert {"permutation_invariant", "exact_duplicate_invariant", "ledger_verified"} <= names["S4"]
    assert {"predicted_never_enters_evidence_ledger", "no_future_leakage"} <= names["S5"]
    assert {"proposals_never_evidence", "fails_closed"} <= names["S8"]
    assert {"facade_matches_w5_environment", "end_to_end_reproducible"} <= names["S9"]


def test_every_gate_criterion_is_measured_with_an_interval_except_the_documented_gap(smoke_run):
    """Each stage reports its gate metrics as confidence intervals over clusters (never a bare point value), and together the stages measure every criterion
    of every gate; the one exception is G1's Stage 0A parity (B-001), which no stage here can measure."""
    from rhan.evaluation.collectors import METRIC_SOURCES
    from rhan.evaluation.gates import default_gate_specs
    measured = {}
    for sid, m in manifests(smoke_run.dir).items():
        for gid, metrics in ((m.get("metrics") or {}).get("gates") or {}).items():
            for name, ci in metrics.items():
                assert isinstance(ci, dict) and {"estimate", "lo", "hi", "n_clusters"} <= set(ci), (sid, gid, name, "a bare value carries no uncertainty")
                assert all(math.isfinite(ci[k]) for k in ("estimate", "lo", "hi")), (sid, gid, name)
                assert ci["lo"] <= ci["hi"] and ci["n_clusters"] >= 1, (sid, gid, name)
                measured.setdefault(gid, {}).setdefault(name, set()).add(sid)
    gaps = {(gid, c.metric) for gid, spec in default_gate_specs().items() for c in spec.criteria if c.metric not in measured.get(gid, {})}
    ext = {(gid, c.metric) for gid, spec in default_gate_specs().items() if gid in ("G11", "G12") for c in spec.criteria}      # S10/G11 and the G12 fixture harness are not part of the core smoke run
    assert gaps - ext == {("G1", "stage0a_feature_parity_abs_diff")}
    for gid, spec in default_gate_specs().items():
        for c in spec.criteria:
            if (gid, c.metric) not in gaps:
                assert measured[gid][c.metric] & set(METRIC_SOURCES[gid]), f"{gid}.{c.metric} is measured only by {sorted(measured[gid][c.metric])}, which the collector does not read"


def test_no_manifest_describes_itself_as_validated(smoke_run):
    """Claims and notes of a smoke run: measurements, never validation (``UNVALIDATED`` is the only form of the word allowed)."""
    assert overclaims("the model is validated and calibrated") and not overclaims("UNVALIDATED descriptors, uncalibrated")
    for sid, m in manifests(smoke_run.dir).items():
        for text in list(m.get("claims") or []) + list(m.get("notes") or []):
            assert not overclaims(text), f"{sid}: {text[:120]}"
        first = m["claims"][0].lower()
        assert any(w in first for w in ("scope", "simulated", "unvalidated", "no research claim", "smoke")), f"{sid}: the first claim does not name its scope"


def test_run_reader_is_read_only_and_refuses_unfinished_stages(smoke_run, tmp_path):
    rd = RunReader(smoke_run.dir)
    assert rd.summary() == {s: "DONE" for s in STAGE_ORDER} and rd.is_done("S5")
    rd.require("S0", "S3")
    partial = smoke_run.copy_to(tmp_path / "partial")
    truncate_from(partial.dir, "S4")
    with pytest.raises(StageBlocked, match="S4"):
        RunReader(partial.dir).require("S0", "S4")


# ------------------------------------------------------------------------------------------------------------------ reproducibility
def test_second_run_skips_every_stage_and_rewrites_nothing(smoke_copy):
    before = {sid: (smoke_copy.dir / "stages" / name / "manifest.json").read_bytes() for sid, name in
              ((s, RunLayout(smoke_copy.dir).stage_dir(s).name) for s in STAGE_ORDER)}
    again = PipelineRunner(smoke_copy.dir, smoke_copy.cfg).run_all()
    assert all(r.skipped and r.status == StageStatus.DONE and r.exit_code == 0 for r in again)
    after = {sid: (smoke_copy.dir / "stages" / name / "manifest.json").read_bytes() for sid, name in
             ((s, RunLayout(smoke_copy.dir).stage_dir(s).name) for s in STAGE_ORDER)}
    assert before == after


def test_independent_run_reproduces_every_stage_bit_for_bit(smoke_run, tmp_path):
    """Two runs of one config in two directories: every output file of every stage has the same sha256 (hence the same stage digest)."""
    other = tmp_path / "second"
    results = PipelineRunner(other, smoke_run.cfg).run_all()
    assert all(r.status == StageStatus.DONE for r in results)
    a, b = manifests(smoke_run.dir), manifests(other)
    for sid in STAGE_ORDER:
        diff = sorted(set(a[sid]["outputs"]) ^ set(b[sid]["outputs"])) + sorted(k for k in a[sid]["outputs"] if k in b[sid]["outputs"] and
                                                                                    a[sid]["outputs"][k] != b[sid]["outputs"][k])
        assert not diff, f"{sid}: outputs differ between two runs of the same config: {diff[:6]}"
        assert a[sid]["digest"] == b[sid]["digest"], sid


def test_a_different_seed_or_config_is_a_different_run(smoke_copy):
    d = smoke_copy.cfg.to_dict()
    with pytest.raises(ResumeError, match="different experiment"):
        PipelineRunner(smoke_copy.dir, RunConfig.from_dict({**d, "seed": smoke_copy.cfg.seed + 1}))
    d2 = json.loads(json.dumps(d))
    d2["data"]["synthetic_noise"] = 1.5
    with pytest.raises(ResumeError, match="different experiment"):
        PipelineRunner(smoke_copy.dir, RunConfig.from_dict(d2))


def test_runtime_fields_do_not_change_the_run_identity(smoke_copy):
    """Where the data is mounted, how many GPUs, session limits and checkpoint cadence are properties of the SESSION, not of the experiment: a run started
    on one Kaggle session must resume on the next one even if they differ."""
    d = json.loads(json.dumps(smoke_copy.cfg.to_dict()))
    d["max_session_seconds"], d["session_safety_s"] = 3600.0, 60.0
    d["data"].update({"num_gpus": 2, "data_root": "/somewhere/else", "cache_root": "/another/place"})
    d["stages"].setdefault("S1", {}).setdefault("train", {}).update({"checkpoint_every_steps": 7, "log_every_steps": 3})
    cfg = RunConfig.from_dict(d)
    assert cfg.identity_hash() == smoke_copy.cfg.identity_hash()
    assert all(r.skipped and r.status == StageStatus.DONE for r in PipelineRunner(smoke_copy.dir, cfg).run_all())          # same run: nothing recomputed


def test_a_default_written_out_is_the_same_experiment_and_a_changed_hyperparameter_is_not(smoke_copy):
    base = smoke_copy.cfg
    d = json.loads(json.dumps(base.to_dict()))
    d["stages"].setdefault("S3", {})["n_boot"] = base.stage_config("S3").n_boot              # the default, now explicit
    assert RunConfig.from_dict(d).identity_hash() == base.identity_hash()
    d["stages"]["S3"]["n_boot"] = base.stage_config("S3").n_boot + 1
    assert RunConfig.from_dict(d).identity_hash() != base.identity_hash()
    d2 = json.loads(json.dumps(base.to_dict()))
    d2["stages"].setdefault("S1", {}).setdefault("train", {})["lr"] = 0.123                  # an optimisation hyperparameter inside a nested train dict
    assert RunConfig.from_dict(d2).identity_hash() != base.identity_hash()


# ------------------------------------------------------------------------------------------------------------------ tamper / stale / force
def test_a_modified_output_is_detected_refused_and_force_recomputes_it_identically(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    runner = PipelineRunner(smoke_copy.dir, smoke_copy.cfg)
    ref = layout.load_manifest("S3")
    target = layout.stage_dir("S3") / "calibrator.json"
    target.write_text(target.read_text().replace("{", '{"tampered": true, ', 1))
    audit = runner.verify()
    assert not audit["ok"] and any("S3" in i and "calibrator.json" in i for i in audit["issues"])
    assert not verify_run_dir(smoke_copy.dir)["ok"]
    with pytest.raises(IntegrityError, match="outputs changed on disk"):
        runner.run_stage("S3")
    r = runner.run_stage("S3", force=True)
    assert r.status == StageStatus.DONE and not r.skipped
    archived = list((smoke_copy.dir / "stages" / "_superseded").glob("S3_reliability-*"))
    assert len(archived) == 1
    assert "tampered" in (archived[0] / "calibrator.json").read_text(), "the tampered directory must be archived, not overwritten"
    assert "tampered" not in target.read_text()
    assert layout.load_manifest("S3")["digest"] == ref["digest"]                       # deterministic recomputation: downstream stays valid
    assert runner.verify()["ok"] and layout.summary() == {s: "DONE" for s in STAGE_ORDER}


def test_a_changed_identity_is_refused_without_force(smoke_copy):
    layout = RunLayout(smoke_copy.dir)
    m = layout.load_manifest("S1")
    m["config_hash"] = "0" * 16                                                         # as if S1 had been produced under another configuration
    layout.manifest_path("S1").write_text(json.dumps(m))
    with pytest.raises(ResumeError, match="different identity"):
        PipelineRunner(smoke_copy.dir, smoke_copy.cfg).run_stage("S1")


def test_removing_an_upstream_stage_makes_downstream_stale_and_blocked_until_it_is_recomputed(smoke_copy):
    import shutil
    layout = RunLayout(smoke_copy.dir)
    runner = PipelineRunner(smoke_copy.dir, smoke_copy.cfg)
    shutil.rmtree(layout.stage_dir("S2"))
    assert layout.status("S2") == StageStatus.PENDING
    stale = [s for s in STAGE_ORDER if layout.status(s) == StageStatus.STALE]
    assert stale == ["S3", "S4", "S5", "S7", "S8", "S9"]                                 # exactly the stages that consumed S2 (directly or transitively)
    audit = runner.verify()
    assert not audit["ok"] and sum("STALE" in i for i in audit["issues"]) == len(stale)
    with pytest.raises(StageBlocked, match="S2=PENDING"):
        runner.run_stage("S3")
    blocked = runner.run_stages(["S3"])[0]
    assert blocked.exit_code == EXIT_BLOCKED and blocked.skipped
    assert runner.run_stage("S2").status == StageStatus.DONE                              # recomputed deterministically ...
    assert layout.summary() == {s: "DONE" for s in STAGE_ORDER} and runner.verify()["ok"]  # ... so every downstream result is valid again, untouched


# ------------------------------------------------------------------------------------------------------------------ failure and blocking
def test_a_failing_stage_leaves_an_honest_manifest_and_can_be_rerun(smoke_copy, monkeypatch):
    import rhan.orchestration.stage_perception as sp
    layout = truncate_from(smoke_copy.dir, "S1")
    runner = PipelineRunner(smoke_copy.dir, smoke_copy.cfg)
    real = sp.run_s1

    def boom(ctx):
        raise RuntimeError("disk exploded")
    monkeypatch.setattr(sp, "run_s1", boom)
    with pytest.raises(RuntimeError, match="disk exploded"):
        runner.run_stage("S1")
    m = layout.load_manifest("S1")
    assert m["status"] == "FAILED" and "disk exploded" in m["error"] and "Traceback" in m["traceback"] and m["outputs"] == {}
    assert layout.status("S1") == StageStatus.FAILED
    assert runner.run_stages(["S8"])[0].exit_code == EXIT_BLOCKED                         # nothing downstream runs on a failed stage
    monkeypatch.setattr(sp, "run_s1", real)
    r = runner.run_stage("S1")
    assert r.status == StageStatus.DONE and r.manifest["resumed"] is True


def test_a_blocked_stage_records_its_reason_and_blocks_downstream(smoke_copy, monkeypatch):
    import rhan.orchestration.stage_perception as sp
    layout = truncate_from(smoke_copy.dir, "S1")
    runner = PipelineRunner(smoke_copy.dir, smoke_copy.cfg)

    def refuse(ctx):
        raise StageBlocked("a documented precondition is unmet")
    monkeypatch.setattr(sp, "run_s1", refuse)
    r = runner.run_stage("S1")
    assert r.status == StageStatus.BLOCKED and r.exit_code == EXIT_BLOCKED and "precondition" in r.message
    m = layout.load_manifest("S1")
    assert m["status"] == "BLOCKED" and "precondition" in m["blocked_reason"]
    assert runner.run_stages(["S1", "S8"])[-1].exit_code == EXIT_BLOCKED


def test_a_stage_cannot_run_before_its_inputs_exist(smoke_copy):
    truncate_from(smoke_copy.dir, "S0")
    with pytest.raises(StageBlocked, match="S0=PENDING"):
        PipelineRunner(smoke_copy.dir, smoke_copy.cfg).run_stage("S1")


# ------------------------------------------------------------------------------------------------------------------ pause and resume, stage level
# (stage, polls before the stop).  A poll is one optimizer step: S1 has 300 in total, S2 550 (250 mask-head steps, then 300 object-encoder steps), S3 300, S5 1200,
# S6 800.  Each stage is stopped early and late, S2 once in each of its two training phases.  S0 (synthetic) has no pause points: its shard-level pause is covered
# by the extraction tests.
PAUSE_CASES = [("S1", 40), ("S1", 250), ("S2", 40), ("S2", 300), ("S3", 40), ("S3", 250), ("S5", 60), ("S5", 700), ("S6", 60), ("S6", 500)]


@pytest.mark.parametrize("stage_id,polls", PAUSE_CASES, ids=[f"{s}-after-{n}" for s, n in PAUSE_CASES])
def test_a_paused_stage_resumes_to_the_identical_result(smoke_run, tmp_path, stage_id, polls):
    run = smoke_run.copy_to(tmp_path / "run")
    layout = truncate_from(run.dir, stage_id)
    first = PipelineRunner(run.dir, run.cfg, session=StopAfter(n=polls)).run_stage(stage_id)
    assert first.status == StageStatus.PAUSED and first.exit_code == EXIT_PAUSED, "the stage finished before the requested stop: raise `polls`"
    m = layout.load_manifest(stage_id)
    assert m["status"] == "PAUSED" and m["outputs"] == {} and "stop requested" in m["session"]["stop_reason"]
    assert layout.status(stage_id) == StageStatus.PAUSED
    runner = PipelineRunner(run.dir, run.cfg)
    for dependent in (x for x in STAGE_ORDER if stage_id in runner.requires(x)):                                   # nothing consumes a paused stage
        r = runner.run_stages([dependent])[0]
        assert r.exit_code == EXIT_BLOCKED and f"{stage_id}=PAUSED" in r.message, (dependent, r.message)
    second = PipelineRunner(run.dir, run.cfg).run_stage(stage_id)
    assert second.status == StageStatus.DONE and second.manifest["resumed"] is True
    ref = RunLayout(smoke_run.dir).load_manifest(stage_id)
    changed = sorted(k for k in set(ref["outputs"]) | set(second.manifest["outputs"]) if ref["outputs"].get(k) != second.manifest["outputs"].get(k))
    assert not changed, f"{stage_id}: resuming after {polls} polls changed {changed[:6]}"
    assert second.manifest["digest"] == ref["digest"]


def test_run_stops_at_the_first_paused_stage_and_resume_continues_from_there(smoke_run, tmp_path):
    run = smoke_run.copy_to(tmp_path / "run")
    layout = truncate_from(run.dir, "S1")
    res = PipelineRunner(run.dir, run.cfg, session=StopAfter(n=40)).run_all()
    assert [(r.stage_id, r.status, r.skipped) for r in res] == [("S0", StageStatus.DONE, True), ("S1", StageStatus.PAUSED, False)]   # S2... were not started
    assert layout.summary()["S0"] == "DONE" and layout.summary()["S1"] == "PAUSED" and layout.summary()["S2"] == "PENDING"
    done = PipelineRunner(run.dir, run.cfg).run_all()
    assert all(r.status == StageStatus.DONE for r in done)
    assert [r.skipped for r in done][:1] == [True]                                              # S0 was already finished and verified
    assert [r.skipped for r in done][1:2] == [False] and RunLayout(run.dir).load_manifest("S1")["resumed"] is True
    for sid in STAGE_ORDER:
        assert layout.load_manifest(sid)["digest"] == RunLayout(smoke_run.dir).load_manifest(sid)["digest"], sid


# ------------------------------------------------------------------------------------------------------------------ held-out categories (step 2)
def test_held_out_classes_never_enter_the_class_space_or_a_split(smoke_run):
    layout = RunLayout(smoke_run.dir)
    s0 = layout.stage_dir("S0") if hasattr(layout, "stage_dir") else next(smoke_run.dir.glob("stages/S0*"))
    audit = json.loads((s0 / "audit.json").read_text())
    assert audit["passed"] and audit["ood"]["image_overlap_with_in_distribution"] == 0 and audit["ood"]["sequence_overlap_with_in_distribution"] == 0
    splits = json.loads((s0 / "splits.json").read_text())
    in_seqs = {s for v in splits["roles"].values() for s in v}
    assert not any(s.startswith("ood-") for s in in_seqs)
    assert all(n.startswith("ood_") for n in audit["ood"]["categories"])


def test_s3_reports_the_novel_category_evaluation(smoke_run):
    s3 = next(smoke_run.dir.glob("stages/S3*"))
    nov = json.loads((s3 / "novel_category_shift.json").read_text())
    assert nov["status"] == "DONE" and nov["n_rows"] > 0
    assert {"shift_score_mahalanobis", "one_minus_max_prob", "ensemble_epistemic"} <= set(nov["auroc_novel_vs_in_distribution"])
    assert set(nov["acceptance_by_selective_rule"]) == {"threshold_at_target_coverage", "risk_controlled_threshold", "conformal_risk_threshold"}
    crc = json.loads((s3 / "selective.json").read_text())["conformal_risk_control"]
    assert "sample_size_floor" in crc
    assert (s3 / "calibration_under_shift.json").exists()


def test_s3_novelty_operating_point_and_multi_level_calibration(smoke_run):
    s3 = next(smoke_run.dir.glob("stages/S3*"))
    nov = json.loads((s3 / "novel_category_shift.json").read_text())
    op = nov["operating_point"]
    assert set(op["calibration_categories"]).isdisjoint(op["test_categories"]) and op["test_categories"]
    assert {"mixture_conformal", "in_distribution_conformal", "target_coverage"} <= set(op["reference_policies_on_test_categories"])
    assert "per_category" in nov and "tradeoff_curve" in nov
    cal = json.loads((s3 / "calibration_under_shift.json").read_text())
    assert cal["status"] == "DONE" and len(cal["fit_levels_sigma"]) >= 2 and cal["never_seen_by_any_calibrator"]
    assert {"clean_fit", "shift_aware_single_level", "shift_aware_multi_level", "raw_softmax"} <= set(cal["by_level"])


def test_g8_at_scale_harness_applies_the_preregistered_verdict_rules(smoke_run):
    import json as _json
    from pathlib import Path as _P
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.g8_scale import load_prereg, run_g8, verdict
    cfg = RunConfig.from_run_dir(smoke_run.dir)
    summ = run_g8(smoke_run.dir, cfg, [{"stand_in": "rule_based"}], tag="pytest", n_episodes=6, device="cpu", dtype="")
    v = summ["models"]["rule_based"]
    assert summ["prereg"]["id"] == "g8_margins_v2" and summ["exploratory"] is False and summ["margins_used"]["spend"] == 0.6
    assert summ["prereg_frozen_in_this_run"] is False                                              # nothing was frozen into this smoke run
    assert v["verdict"] == "UNDERPOWERED" and any("episodes" in r for r in v["reasons"])         # the smoke fixture has far fewer than 250 episodes
    comp_file = _json.loads((_P(smoke_run.dir) / "evaluation" / "g8_pytest" / "rule_based" / "controller_comparison.json").read_text())
    assert comp_file["positive_control"]["passed_by_the_gate"] in (True, False) and "truly_equal" in comp_file["power"]
    assert [c["name"] for c in comp_file["noninferiority"]["criteria"]] == ["nll", "accuracy", "spend"] and comp_file["margins"]["margin_spend"] == 0.6
    pre = load_prereg()

    def crit(**met):
        return [{"name": n, "estimate": 0.0, "bound": 0.1, "bound_kind": "upper", "limit": 0.05, "met": m} for n, m in met.items()]
    comp = {"noninferiority": {"passed": True, "criteria": crit(nll=True, accuracy=True, spend=True)}, "negative_control": {"flagged_by_the_gate": True},
            "positive_control": {"passed_by_the_gate": True}, "power": {"truly_equal": {"joint_power": 0.9, "required_episodes": 200}},
            "n_episodes": 300, "fallback": {"decisions": 100, "fallback_used": 5}}
    assert verdict(comp, pre, False)["verdict"] == "NONINFERIOR"
    comp["noninferiority"] = {"passed": False, "criteria": crit(nll=True, accuracy=True, spend=False)}
    out = verdict(comp, pre, False)
    assert out["verdict"] == "NOT_SHOWN" and any(r.startswith("spend:") and "not met" in r for r in out["reasons"]), "NOT_SHOWN says which criterion failed"
    comp["positive_control"]["passed_by_the_gate"] = False
    assert verdict(comp, pre, False)["verdict"] == "UNDERPOWERED"
    comp["positive_control"]["passed_by_the_gate"] = True
    comp["power"]["truly_equal"]["joint_power"] = 0.5
    assert verdict(comp, pre, False)["verdict"] == "UNDERPOWERED"
    comp["power"]["truly_equal"]["joint_power"] = 0.9
    comp["negative_control"]["flagged_by_the_gate"] = False
    assert verdict(comp, pre, False)["verdict"] == "UNDERPOWERED"
    comp.update({"negative_control": {"flagged_by_the_gate": True}, "fallback": {"decisions": 100, "fallback_used": 60}})
    assert verdict(comp, pre, False)["verdict"] == "UNDERPOWERED"


# ------------------------------------------------------------------------------------------------------------------ degraded views reach S0 (V1.2 regression)
def test_s0_runs_with_degradation_active_and_keeps_clean_and_degraded_stores_apart(tmp_path):
    """V1.1 wrote the store under the degraded name but read it back under the clean one (FileNotFoundError on Kaggle); the smoke fixture never exercised a degraded S0."""
    from pathlib import Path
    base = RunConfig.from_file(Path(__file__).resolve().parents[2] / "configs" / "_base" / "smoke_cpu.yaml")
    d = base.to_dict()
    d["data"].update(kind="png", encoder="random-projection", n_classes=3, seqs_per_class=6, frames=4, ood_synthetic_classes=0)
    out = {}
    for tag, extra in (("clean", {}), ("deg", {"degrade_kinds": ["occlusion", "blur", "lowres"], "degrade_p": 1.0})):
        dd = json.loads(json.dumps(d))
        dd["data"].update(extra)
        cfg = RunConfig.from_dict(dd)
        res = PipelineRunner(tmp_path / tag, cfg).run_stages(["S0"])
        assert [r.status for r in res] == [StageStatus.DONE], tag
        out[tag] = sorted(p.name for p in (tmp_path / tag / "stages").rglob("STORE.json"))
        out[tag + "_dirs"] = sorted(p.parent.name for p in (tmp_path / tag).rglob("STORE.json"))
    assert out["clean_dirs"] == ["features"] and len(out["deg_dirs"]) == 1 and out["deg_dirs"][0].startswith("features_deg-")


def test_g8_enforced_stop_arm_is_exploratory_and_stops_at_accept(smoke_run):
    """D-300: the rule stops at ACCEPT, the (stand-in) model only picks views; the arm is labelled exploratory and records its own prompt version."""
    import json as _json
    from pathlib import Path as _P
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.g8_scale import run_g8
    cfg = RunConfig.from_run_dir(smoke_run.dir)
    summ = run_g8(smoke_run.dir, cfg, [{"stand_in": "rule_based", "name": "rb_enforced", "stop_rule": "enforced"}], tag="pytest_enf", n_episodes=6, device="cpu", dtype="")
    assert summ["exploratory"] is True
    comp = _json.loads((_P(smoke_run.dir) / "evaluation" / "g8_pytest_enf" / "rb_enforced" / "controller_comparison.json").read_text())
    beh = comp["behaviour"]
    assert beh["ignored_accept_rate"] in (0.0, None) and set(beh["prompt_versions"]) <= {"v1+enforced-stop"}
    assert comp["harness"]["audit_log_chain_verified_and_complete"] is True


def test_g8_resumes_from_the_episode_checkpoint_to_the_identical_result(smoke_run):
    """D-301: an interrupted run (episodes 3.. lost, audit log holding a half-written episode) continues and ends with the same numbers and audit head."""
    import json as _json
    from pathlib import Path as _P
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.g8_scale import run_g8
    cfg = RunConfig.from_run_dir(smoke_run.dir)
    model = [{"stand_in": "rule_based", "name": "rb_resume"}]
    run_g8(smoke_run.dir, cfg, model, tag="pytest_res", n_episodes=6, device="cpu", dtype="")
    out = _P(smoke_run.dir) / "evaluation" / "g8_pytest_res" / "rb_resume"
    first = _json.loads((out / "controller_comparison.json").read_text())
    cache = out / "_work" / "episode_cache"
    assert len(list(cache.glob("ep_*.pkl"))) == 6
    for j in range(3, 6):                                                    # simulate a kill after episode 2: later checkpoints missing ...
        (cache / f"ep_{j:05d}.pkl").unlink()
    audit = out / "_work" / "controller_audit.jsonl"
    audit.write_text(audit.read_text() + audit.read_text().splitlines()[0] + "\n")   # ... and a stray line from the half-finished episode 3
    run_g8(smoke_run.dir, cfg, model, tag="pytest_res", n_episodes=6, device="cpu", dtype="")
    again = _json.loads((out / "controller_comparison.json").read_text())
    assert again["audit_log"] == first["audit_log"] and again["table"] == first["table"] and again["behaviour"] == first["behaviour"]
    assert again["harness"] == first["harness"] and again["noninferiority"] == first["noninferiority"]
    summ = _json.loads((out.parent / "g8_summary.json").read_text())
    assert any("resumed from a per-episode checkpoint: 3 of 6" in n for n in summ["models"]["rb_resume"]["notes"])
