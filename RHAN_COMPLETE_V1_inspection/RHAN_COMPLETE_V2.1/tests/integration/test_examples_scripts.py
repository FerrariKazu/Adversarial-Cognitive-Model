"""The example programs and the command-line scripts, run the way a user runs them: as separate processes, from another directory, with no PYTHONPATH.

Examples: each one prints the claims it exists to demonstrate (the claims are asserted, not just "exit code 0"), reads the run and never writes into it,
fails with a message rather than a traceback when pointed at something that is not a finished run, and prints the same thing twice.
Scripts: each is a thin wrapper over exactly one CLI command (the command behaviour itself is covered by ``test_cli.py``); what is pinned here is the wiring.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline_support import tree_digest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
SCRIPTS = ROOT / "scripts"
SMOKE_CONFIG = ROOT / "configs" / "integrated" / "smoke_cpu.yaml"
RUN_EXAMPLES = ["single_image", "multi_view_sequence", "belief_revision", "evidence_trace", "active_observation", "world_model_prediction"]
EXAMPLE_NAMES = [*RUN_EXAMPLES, "controlled_experiment"]                      # the last one needs no run: it simulates its own closed causal world
SCRIPT_COMMANDS = {"preflight": "preflight", "audit_data": "audit-data", "extract_features": "extract-features", "train_stage": "train", "resume_training": "resume",
                   "evaluate": "evaluate", "export_artifacts": "export", "verify_artifacts": "verify-artifacts"}


def run(args, cwd, timeout=600):
    """A fresh interpreter in another directory, without PYTHONPATH: the scripts must find the package from their own location."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "RHAN_TEST_SMOKE_RUN", "RHAN_TEST_S1_RUN")}
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def outputs(smoke_run, tmp_path_factory):
    """Every example run once against the shared smoke run (read-only), with the run's tree digest before and after."""
    cwd = tmp_path_factory.mktemp("examples_cwd")
    before = tree_digest(smoke_run.dir)
    res = {name: run([EXAMPLES / f"{name}.py", *(["--run-dir", smoke_run.dir] if name in RUN_EXAMPLES else [])], cwd) for name in EXAMPLE_NAMES}
    return res, before, tree_digest(smoke_run.dir)


# ------------------------------------------------------------------------------------------------------------------ examples
def test_the_examples_directory_is_exactly_the_documented_set():
    assert sorted(p.stem for p in EXAMPLES.glob("*.py") if p.stem != "_common") == sorted(EXAMPLE_NAMES)


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_an_example_succeeds_cleanly(outputs, name):
    r = outputs[0][name]
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stderr == "", "no warnings and no tracebacks on stderr"
    assert len(r.stdout.strip().splitlines()) >= 5


def test_the_examples_never_write_into_the_run(outputs):
    _, before, after = outputs
    assert before == after


def test_single_image_shows_that_abstaining_is_a_decision_and_malformed_input_is_refused(outputs):
    out = outputs[0]["single_image"].stdout
    lines = {ln.split(":")[0].strip(): ln for ln in out.splitlines()}
    decisions = [ln for ln in out.splitlines() if ln.startswith("decision :")]
    assert "ABSTAIN" in decisions[0] and "REQUEST_EVIDENCE" in decisions[1], "same evidence: ABSTAIN when nothing more can be asked, REQUEST_EVIDENCE when it can"
    assert all("reliability=UNVALIDATED" in d for d in decisions)
    assert "post-hoc probability vector attached = True" in out and "do NOT read these probabilities as calibrated" in out
    assert "verified: True" in out and "provenance = OBSERVED" in out
    assert "refused  : wrong length" in out and "refused  : NaN" in out and "(unchanged)" in out
    assert out.index("decision :") < out.index("recorded label"), "the label is shown only after the decision"
    assert "ledger" in lines


def test_multi_view_sequence_shows_the_decision_per_step_and_the_reference_equality(outputs):
    out = outputs[0]["multi_view_sequence"].stdout
    rows = [ln for ln in out.splitlines() if re.match(r"^\s+\d+\s", ln)]
    assert len(rows) >= 2 and rows[0].split()[1] == "init" and "reliability=UNVALIDATED" in rows[0]
    assert re.search(r"max \|diff\| = [0-9.]+e-\d+", out) and float(re.search(r"max \|diff\| = ([0-9.e-]+)", out).group(1)) <= 1e-6
    assert "not a claim of correctness" in out and "confident wrong ACCEPT here is expected and is not hidden" in out
    n = int(re.search(r"evidence records: (\d+)", out).group(1))
    assert n == len(rows), "one evidence record per row"


def test_belief_revision_shows_a_reversal_and_a_verified_ledger(outputs):
    out = outputs[0]["belief_revision"].stdout
    assert "REVERSAL" in out and "the evidence now comes from a sequence of another class" in out
    assert re.search(r"ledger: \d+ entries; verified: True", out)
    tops = [ln.split()[5] for ln in out.splitlines() if re.match(r"^\s+\d+\s+[AB]\s", ln)]
    assert tops[0] != tops[-1], "the leading class changed when the evidence changed"
    assert "contradiction:" in out and "decision reasons:" in out


def test_evidence_trace_shows_that_an_edit_breaks_the_chain(outputs):
    out = outputs[0]["evidence_trace"].stdout
    assert "re-opened from disk: ok=True" in out and "trace format: rhan-trace/1" in out
    assert out.count("provenance OBSERVED") >= 2 and "reliability status: UNVALIDATED" in out
    assert "after editing entry 1: ok=False" in out and "hash_mismatch" in out


def test_active_observation_compares_under_equal_conditions_and_says_it_is_not_a_test(outputs):
    out = outputs[0]["active_observation"].stdout
    assert "Condition hash equal in every pair: True" in out and "This is not a test: n is tiny and the fixture is synthetic." in out
    assert "provenance INFERRED" in out and "proposals are not evidence" in out
    arms = {ln.split()[1] for ln in out.splitlines() if re.match(r"^seq_\S+\s+\S+\s+\d+\s", ln)}
    assert arms == {"planner", "random"}


def test_world_model_prediction_shows_the_forecast_never_becomes_evidence(outputs):
    out = outputs[0]["world_model_prediction"].stdout
    assert "forecast provenance: PREDICTED" in out and "never evidence" in out
    assert "unchanged by forecasting: True" in out
    assert "ledger refuses a PREDICTED record as evidence" in out and "admits ['OBSERVED']" in out
    assert re.search(r"only the acquired view entered the ledger: 2 evidence records, all \{'OBSERVED'\}", out)


def test_controlled_experiment_identifies_inside_the_space_and_refuses_outside_it(outputs):
    out = outputs[0]["controlled_experiment"].stdout
    assert "hidden truth: X->Y (the engine never sees it)" in out and "IDENTIFIED -> X->Y" in out
    assert "about the real world: False" in out and "provenance of every supporting outcome: ['SIMULATED']" in out and "reliability: UNVALIDATED" in out
    assert "re-derived from the log alone: True" in out and "causal log verified: True" in out
    assert "observational data only" in out and "UNRESOLVED" in out, "without intervening the three hypotheses cannot be told apart"
    assert "OUT_OF_SPACE" in out and "a posterior that ignored the guard" in out
    assert "closed" in out.lower() and "CLOSED, user-specified hypothesis space" in out


@pytest.mark.parametrize("name", ["active_observation", "controlled_experiment", "evidence_trace"])
def test_examples_with_randomness_still_print_the_same_thing_twice(outputs, smoke_run, tmp_path, name):
    again = run([EXAMPLES / f"{name}.py", *(["--run-dir", smoke_run.dir] if name in RUN_EXAMPLES else [])], tmp_path)
    assert again.returncode == 0 and again.stdout == outputs[0][name].stdout


@pytest.mark.parametrize("name", RUN_EXAMPLES)
def test_an_example_without_a_finished_run_says_what_to_do_instead_of_a_traceback(tmp_path, name):
    h = run([EXAMPLES / f"{name}.py", "--help"], tmp_path)
    assert h.returncode == 0 and "--run-dir" in h.stdout and "finished run directory" in h.stdout
    for bad in (tmp_path / "missing", tmp_path):
        r = run([EXAMPLES / f"{name}.py", "--run-dir", bad], tmp_path)
        assert r.returncode == 1 and "Traceback" not in r.stderr and r.stderr.startswith("error: ") and "smoke_cpu.yaml" in r.stderr, (name, r.stderr[-400:])


def test_the_causal_example_needs_no_run_and_writes_nothing(tmp_path):
    r = run([EXAMPLES / "controlled_experiment.py"], tmp_path)
    assert r.returncode == 0 and r.stderr == "" and list(tmp_path.iterdir()) == [], "it simulates its own world: no run directory, no files"


def test_an_example_on_an_unfinished_run_names_the_missing_stages(smoke_copy, tmp_path):
    import shutil
    from rhan.orchestration.context import RunLayout
    shutil.rmtree(RunLayout(smoke_copy.dir).stage_dir("S7"))
    r = run([EXAMPLES / "active_observation.py", "--run-dir", smoke_copy.dir], tmp_path)
    assert r.returncode == 1 and "Traceback" not in r.stderr and "S7" in r.stderr and "not DONE" in r.stderr


# ------------------------------------------------------------------------------------------------------------------ scripts
# standalone tools: not wrappers over one CLI command, each tested in its own file (test_notebooks.py, test_manifest.py, test_smoke_controller_script.py)
STANDALONE_TOOLS = ("make_notebooks", "make_manifest", "smoke_controller_llm", "headroom_probe", "g8_at_scale", "freeze_thresholds", "controller_audit_report", "make_replay",
                    "check_wheel_clean", "demo_dev", "g7_latent_planner_arm", "loopmap_probe", "make_results_table", "g12_harness",
                    "g12_pilot", "g12_dinov2_smoke", "g12_dinov2_kaggle_runner", "make_g12_kaggle_notebook",
                    "make_rhan_v13_architecture", "make_rhan_v13_architecture_v2", "g9_protocol_sweep", "extract_co3d_confirmatory")


def test_the_scripts_directory_is_exactly_the_documented_set():
    assert sorted(p.stem for p in SCRIPTS.glob("*.py")) == sorted([*SCRIPT_COMMANDS, *STANDALONE_TOOLS])
    for tool in STANDALONE_TOOLS:
        src = (SCRIPTS / f"{tool}.py").read_text()
        assert src.startswith("#!/usr/bin/env python3") and 'if __name__ == "__main__":' in src, tool


@pytest.mark.parametrize("script,command", sorted(SCRIPT_COMMANDS.items()))
def test_a_script_is_a_thin_wrapper_over_one_cli_command(tmp_path, script, command):
    src = (SCRIPTS / f"{script}.py").read_text()
    assert src.startswith("#!/usr/bin/env python3") and 'if __name__ == "__main__":' in src, "the guard matters: multi-process workers re-import the script"
    assert f'"{command}"' in src and "sys.exit(main(" in src and "from rhan.orchestration.cli import main" in src
    h = run([SCRIPTS / f"{script}.py", "--help"], tmp_path)
    assert h.returncode == 0 and h.stdout.startswith(f"usage: rhan {command} "), h.stdout[:120]
    assert "Exit codes" in src and "75" in src, "the documented exit codes are listed in the script's docstring"


@pytest.mark.parametrize("script", ["resume_training", "evaluate", "export_artifacts", "verify_artifacts"])
def test_a_script_that_reads_a_run_refuses_a_missing_one_and_creates_nothing(tmp_path, script):
    missing = tmp_path / "nope"
    r = run([SCRIPTS / f"{script}.py", "--run-dir", missing, *(["--out", tmp_path / "bundle"] if script == "export_artifacts" else [])], tmp_path)
    assert r.returncode in (1, 2) and "Traceback" not in r.stderr + r.stdout, (script, r.returncode, (r.stderr + r.stdout)[-600:])
    assert not missing.exists() and not (tmp_path / "bundle").exists()


def test_starting_without_a_config_is_announced_and_a_config_silences_the_announcement(smoke_copy, tmp_path):
    bare = run([SCRIPTS / "audit_data.py", "--run-dir", tmp_path / "bare"], tmp_path)
    assert bare.returncode == 0 and "using the built-in defaults" in bare.stderr and "scope=smoke" in bare.stderr and "Pass --config" in bare.stderr
    configured = run([SCRIPTS / "audit_data.py", "--run-dir", tmp_path / "configured", "--config", SMOKE_CONFIG], tmp_path)
    assert configured.returncode == 0 and "built-in defaults" not in configured.stderr
    existing = run([SCRIPTS / "preflight.py", "--run-dir", smoke_copy.dir], tmp_path)
    assert existing.returncode == 0 and "built-in defaults" not in existing.stderr, "an existing run keeps its own configuration: nothing to announce"


def test_the_scripts_run_a_pipeline_stage_by_stage_and_resume_it(tmp_path):
    rd = tmp_path / "run"
    common = ["--config", SMOKE_CONFIG, "--run-dir", rd]
    pre = run([SCRIPTS / "preflight.py", *common, "--json"], tmp_path)
    assert pre.returncode == 0 and isinstance(json.loads(pre.stdout), dict), pre.stderr[-800:]
    aud = run([SCRIPTS / "audit_data.py", *common], tmp_path)
    assert aud.returncode == 0 and (rd / "audit").exists(), aud.stderr[-800:] + aud.stdout[-800:]
    ext = run([SCRIPTS / "extract_features.py", *common], tmp_path)
    assert ext.returncode == 0 and json.loads((next((rd / "stages").glob("S0_*")) / "manifest.json").read_text())["status"] == "DONE", ext.stderr[-800:] + ext.stdout[-800:]
    s1 = run([SCRIPTS / "train_stage.py", "S1", *common], tmp_path)
    assert s1.returncode == 0 and json.loads((next((rd / "stages").glob("S1_*")) / "manifest.json").read_text())["status"] == "DONE", s1.stderr[-800:] + s1.stdout[-800:]
    blocked = run([SCRIPTS / "train_stage.py", "S9", *common], tmp_path)
    assert blocked.returncode == 2 and "Traceback" not in blocked.stderr, "an upstream stage that is not DONE is BLOCKED (exit 2), not a crash"
    res = run([SCRIPTS / "resume_training.py", "--run-dir", rd, "--upto", "S2"], tmp_path)
    assert res.returncode == 0 and json.loads((next((rd / "stages").glob("S2_*")) / "manifest.json").read_text())["status"] == "DONE", res.stderr[-800:] + res.stdout[-800:]


def test_the_evaluate_export_and_verify_scripts_on_a_finished_run(smoke_copy, tmp_path):
    before_stages = tree_digest(smoke_copy.dir / "stages")
    ev = run([SCRIPTS / "evaluate.py", "--run-dir", smoke_copy.dir, "--partition", "dev", "--sequences", "3", "--tag", "script-check"], tmp_path)
    assert ev.returncode == 0, ev.stderr[-800:] + ev.stdout[-800:]
    report = json.loads((smoke_copy.dir / "evaluation" / "script-check" / "G10.json").read_text())
    assert report["counts_as_evidence"] is False and report["status"] == "BLOCKED", "a development evaluation is never evidence; G10 needs Stage 1B (B-001, B-009)"
    assert tree_digest(smoke_copy.dir / "stages") == before_stages, "evaluating writes under evaluation/<tag>/ only: no stage directory changes"
    bundle = tmp_path / "bundle"
    ex = run([SCRIPTS / "export_artifacts.py", "--run-dir", smoke_copy.dir, "--out", bundle], tmp_path)
    assert ex.returncode == 0 and (bundle / "MANIFEST.sha256").exists(), ex.stderr[-800:] + ex.stdout[-800:]
    assert run([SCRIPTS / "verify_artifacts.py", "--target", bundle], tmp_path).returncode == 0
    assert run([SCRIPTS / "verify_artifacts.py", "--run-dir", smoke_copy.dir], tmp_path).returncode == 0
    victim = next(p for p in sorted((bundle / "files").rglob("*")) if p.is_file() and p.stat().st_size > 8)
    victim.write_bytes(victim.read_bytes()[:-1] + bytes([victim.read_bytes()[-1] ^ 1]))
    bad = run([SCRIPTS / "verify_artifacts.py", "--target", bundle], tmp_path)
    assert bad.returncode != 0 and "Traceback" not in bad.stderr, "one flipped bit in one exported file must fail verification"
