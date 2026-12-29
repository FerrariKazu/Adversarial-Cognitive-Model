"""The command line as a person meets it: configuration handling, exit codes, pause and resume, validate / evaluate / export / verify, and real signals.

Commands run IN-PROCESS through ``main`` (fast, output captured) except where only a real process will do: the module entry point, SIGTERM, SIGKILL and the
second-signal abort.  Everything here is the synthetic smoke fixture: these tests establish that the tool behaves and reports honestly, not that anything it
measures is scientifically valid.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
try:
    import tomllib
except ImportError:                 # Python 3.10
    import tomli as tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline_support import g10_spec_file, truncate_from
from rhan.core.errors import ConfigError
from rhan.core.hashing import sha256_file
from rhan.evaluation.blockers import BLOCKERS
from rhan.orchestration.cli import apply_overrides, build_parser, load_run_config, main
from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import STAGE_ORDER, RunLayout, StageStatus
from rhan.orchestration.export import verify_bundle, verify_run_dir

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "integrated" / "smoke_cpu.yaml"
LONG = ("--set", "stages.S1.train.max_steps=400000")          # S1 that cannot finish in a test: the signal tests interrupt it


def cli(capsys, *argv):
    code = main([str(a) for a in argv])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def read_json(p):
    return json.loads(Path(p).read_text())


@pytest.fixture(scope="module")
def s0s1(tmp_path_factory):
    """A real run of S0 and S1 started from the command line (seed 7, a name of its own).  Read-only: copy it before changing anything."""
    run = tmp_path_factory.mktemp("cli_s0s1") / "run"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(["train", "--run-dir", str(run), "--config", str(CONFIG), "--seed", "7", "--name", "cli-run", "--stages", "S0,S1"])
    return SimpleNamespace(dir=run, code=code, out=out.getvalue())


@pytest.fixture
def s0s1_copy(s0s1, tmp_path):
    dst = tmp_path / "run"
    shutil.copytree(s0s1.dir, dst)
    return dst


# ------------------------------------------------------------------------------------------------------------------ simple commands
def test_blockers_lists_every_open_blocker_in_text_and_json(capsys):
    code, out, _ = cli(capsys, "blockers")
    assert code == 0 and all(f"{k}:" in out for k in BLOCKERS) and "B-001" in out
    code, out, _ = cli(capsys, "blockers", "--json")
    assert code == 0 and json.loads(out) == dict(BLOCKERS)


def test_no_command_and_unknown_options_are_argparse_errors_with_exit_code_2(capsys):
    for argv in ([], ["frobnicate"], ["train", "--no-such-option"], ["verify-artifacts", "--expect-sha256"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2, argv
    assert "usage" in capsys.readouterr().err.lower()


def test_status_of_a_finished_run_in_text_and_json(smoke_run, capsys):
    code, out, _ = cli(capsys, "status", "--run-dir", smoke_run.dir)
    assert code == 0 and "rhan-smoke-integrated" in out and out.count("DONE") == len(STAGE_ORDER) and "PENDING" not in out
    code, out, _ = cli(capsys, "status", "--run-dir", smoke_run.dir, "--json")
    payload = json.loads(out)
    assert code == 0 and payload["run"]["seed"] == 5 and [r["stage"] for r in payload["stages"]] == list(STAGE_ORDER)
    assert {r["status"] for r in payload["stages"]} == {"DONE"} and {r["scope"] for r in payload["stages"]} == {"smoke"}


def test_status_without_a_run_is_blocked_not_a_crash(tmp_path, capsys):
    code, _, err = cli(capsys, "status")
    assert code == 2 and err.startswith("BLOCKED:") and "--run-dir is required" in err
    code, _, err = cli(capsys, "status", "--run-dir", tmp_path / "nothing-here")
    assert code == 2 and "not a run directory" in err and "Traceback" not in err


# ------------------------------------------------------------------------------------------------------------------ configuration
def test_overrides_are_applied_in_order_parsed_as_yaml_and_never_mutate_their_input():
    base = {"seed": 5, "data": {"scope": "smoke", "n_classes": 4}, "stages": {}}
    snapshot = json.loads(json.dumps(base))
    out = apply_overrides(base, ["data.n_classes=6", "stages.S3.ensemble_members=3", "stages.S5.train.betas=[0.8, 0.9]", "name=abc def", "data.n_classes=7",
                                 "stages.S1.train.amp=false", "max_session_seconds=null", "stages.S9.budget=2.5"])
    assert base == snapshot
    assert out["data"]["n_classes"] == 7 and out["stages"]["S3"] == {"ensemble_members": 3} and out["stages"]["S5"]["train"]["betas"] == [0.8, 0.9]
    assert out["name"] == "abc def" and out["stages"]["S1"]["train"]["amp"] is False and out["max_session_seconds"] is None and out["stages"]["S9"]["budget"] == 2.5
    with pytest.raises(ConfigError, match="key=value"):
        apply_overrides(base, ["data.n_classes"])
    with pytest.raises(ConfigError, match="is not a section"):
        apply_overrides(base, ["seed.x=1"])


def test_run_config_precedence_file_then_flags_then_set(tmp_path):
    p = build_parser()
    args = p.parse_args(["train", "--run-dir", str(tmp_path / "r"), "--config", str(CONFIG), "--seed", "9", "--name", "mine", "--max-session-hours", "5",
                         "--set", "seed=11", "--set", "stages.S9.budget=3.0"])
    cfg = load_run_config(args)
    assert cfg.name == "mine" and cfg.seed == 11, "--set is applied after --seed"
    assert cfg.max_session_seconds == 5 * 3600.0 and cfg.stages["S9"]["budget"] == 3.0
    assert RunConfig.from_file(CONFIG).seed == 5, "the file itself is untouched"
    plain = load_run_config(p.parse_args(["train", "--run-dir", str(tmp_path / "r")]))
    assert plain.to_dict() == RunConfig().to_dict(), "no file, no run directory: the library defaults"
    with pytest.raises(ConfigError, match="no run_config.json"):
        load_run_config(p.parse_args(["status", "--run-dir", str(tmp_path / "r")]), run_dir_required_config=True)


def test_an_existing_runs_own_configuration_is_used_when_no_file_is_given(s0s1, tmp_path):
    p = build_parser()
    cfg = load_run_config(p.parse_args(["resume", "--run-dir", str(s0s1.dir)]))
    assert cfg.seed == 7 and cfg.name == "cli-run" and cfg.identity_hash() == RunConfig.from_run_dir(s0s1.dir).identity_hash()
    again = load_run_config(p.parse_args(["resume", "--run-dir", str(s0s1.dir), "--set", "stages.S9.budget=9.0"]))
    assert again.identity_hash() != cfg.identity_hash(), "an override of an experiment setting is a different experiment (and the runner will refuse it)"


@pytest.mark.parametrize("extra,message", [
    (["--set", "data.n_classes=abc"], "DataConfig.n_classes: expected an integer"),
    (["--set", "seed=notanint"], "RunConfig.seed: expected an integer"),
    (["--set", "data=null"], "RunConfig.data: expected a mapping"),
    (["--set", "max_session_seconds=soon"], "RunConfig.max_session_seconds: expected a number"),
    (["--set", "data.bogus=1"], "DataConfig: unknown fields ['bogus']"),
    (["--set", "stages.S3.ensamble_members=3"], "ReliabilityConfig: unknown fields ['ensamble_members']"),
    (["--set", "stages.S99.x=1"], "unknown stage ids"),
    (["--set", "stages.S1.train.max_stepz=5"], "stages.S1.train: TrainConfig: unknown fields ['max_stepz']"),
    (["--set", "stages.S1.train.lr=1e-3"], "PyYAML reads `1e-3` as TEXT"),
    (["--set", "stages.S1.train.amp=1"], "TrainConfig.amp: expected true/false"),
    (["--set", "stages.S1.train.betas=0.9"], "TrainConfig.betas: expected a list"),
    (["--set", "data.scope=development"], "needs real data and the pinned frozen encoder"),
    (["--set", "data.frac_test=0.5"], "split fractions must sum to 1"),
    (["--set", "data.kind=imagenet"], "unknown data kind"),
    (["--set", "no-equals-sign"], "--set expects key=value"),
    (["--config", "NOFILE.yaml"], "cannot read the config file"),
    (["--config", "BADYAML.yaml"], "is not valid YAML"),
    (["--config", "NOTMAP.yaml"], "the top level must be a mapping"),
    (["--config", "UNKNOWNKEY.yaml"], "unknown run-config keys ['bogus_key']"),
])
def test_a_bad_configuration_stops_at_load_time_with_exit_2_and_never_a_traceback(extra, message, tmp_path, capsys):
    files = {"BADYAML.yaml": "name: [unclosed\n", "NOTMAP.yaml": "- just\n- a list\n", "UNKNOWNKEY.yaml": "name: x\nbogus_key: 1\n"}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    argv = [str(tmp_path / a) if a in files or a == "NOFILE.yaml" else a for a in extra]
    base = [] if "--config" in extra else ["--config", str(CONFIG)]
    for command in (["audit-data"], ["train", "--run-dir", str(tmp_path / "never-created")]):
        code, _, err = cli(capsys, *command, *base, *argv)
        assert code == 2 and err.startswith("BLOCKED:") and message in err and "Traceback" not in err, (command, err[-300:])
    assert not (tmp_path / "never-created").exists(), "a configuration error must not leave a run directory behind"


def test_the_yaml_shorthand_for_off_in_a_ddp_field_means_the_string_off(tmp_path):
    cfg = RunConfig.from_dict({"stages": {"S1": {"train": {"ddp": False}}}})
    from rhan.orchestration.configs import train_config
    assert train_config("S1", 0, cfg.stages["S1"]["train"]).ddp == "off", "YAML 1.1 reads a bare `off` as false: it must still mean off"


# ------------------------------------------------------------------------------------------------------------------ running stages
def test_a_first_train_creates_the_run_with_the_requested_identity_and_reports_each_stage(s0s1):
    assert s0s1.code == 0
    layout = RunLayout(s0s1.dir)
    run = layout.read_run()
    assert run["name"] == "cli-run" and run["seed"] == 7
    assert layout.summary() == {**{s: "PENDING" for s in STAGE_ORDER}, "S0": "DONE", "S1": "DONE"}
    assert "S0" in s0s1.out and "S1" in s0s1.out and "PENDING" in s0s1.out and "PAUSED" not in s0s1.out
    assert read_json(layout.manifest_path("S0"))["seed"] == 7 and (s0s1.dir / "run_config.json").exists()


def test_running_it_again_is_a_no_op_that_says_so_and_rewrites_nothing(s0s1_copy, capsys):
    before = {p.relative_to(s0s1_copy).as_posix(): p.read_bytes() for p in s0s1_copy.rglob("*") if p.is_file()}
    code, out, _ = cli(capsys, "train", "--run-dir", s0s1_copy, "--config", CONFIG, "--seed", "7", "--name", "cli-run", "--stages", "S0,S1")
    assert code == 0 and out.count("skipped (already DONE, same identity)") == 2
    after = {p.relative_to(s0s1_copy).as_posix(): p.read_bytes() for p in s0s1_copy.rglob("*") if p.is_file()}
    assert after == before


def test_a_different_seed_or_name_on_an_existing_run_is_refused_and_changes_nothing(s0s1_copy, capsys):
    before = (s0s1_copy / "RUN.json").read_bytes()
    code, _, err = cli(capsys, "train", "--run-dir", s0s1_copy, "--config", CONFIG, "--seed", "8", "--stages", "S1")
    assert code == 1 and err.startswith("ERROR: ResumeError") and "different experiment" in err
    code, _, err = cli(capsys, "train", "--run-dir", s0s1_copy, "--config", CONFIG, "--seed", "7", "--name", "cli-run", "--stages", "S1",
                       "--set", "stages.S1.n_boot=77")
    assert code == 1 and "different experiment" in err
    assert (s0s1_copy / "RUN.json").read_bytes() == before and RunLayout(s0s1_copy).summary()["S1"] == "DONE"


def test_resume_continues_an_existing_run_and_never_starts_a_new_one(s0s1_copy, tmp_path, capsys):
    code, out, err = cli(capsys, "resume", "--run-dir", tmp_path / "not-a-run")
    assert code == 2 and "never starts a new run" in err and not (tmp_path / "not-a-run").exists()
    code, out, _ = cli(capsys, "resume", "--run-dir", s0s1_copy, "--upto", "S1")
    assert code == 0 and out.count("skipped (already DONE, same identity)") == 2, "resume needs no --config: it reads the run's own"
    code, _, err = cli(capsys, "resume", "--run-dir", s0s1_copy, "--upto", "S99")
    assert code == 2 and "is not a stage" in err


@pytest.mark.parametrize("argv,message", [
    (["--stages", "S99"], "unknown stage id(s) ['S99']"), (["--stages", ""], "unknown stage id(s)"), (["--stages", "S1,SX"], "['SX']"),
    (["--upto", "S10"], "is not a stage"), (["--stages", "S1", "--upto", "S2"], "alternatives"),
])
def test_bad_stage_selections_are_refused_before_a_run_is_created(argv, message, tmp_path, capsys):
    code, _, err = cli(capsys, "train", "--run-dir", tmp_path / "r", "--config", CONFIG, *argv)
    assert code == 2 and message in err and not (tmp_path / "r").exists()


def test_a_stage_whose_inputs_are_missing_is_blocked_with_exit_2_and_nothing_else_runs(tmp_path, capsys):
    code, out, _ = cli(capsys, "train", "--run-dir", tmp_path / "r", "--config", CONFIG, "--stages", "S3")
    layout = RunLayout(tmp_path / "r")
    assert code == 2 and "upstream not DONE" in out and "BLOCKED" in out
    assert layout.summary() == {s: "PENDING" for s in STAGE_ORDER}, "S3 must not have started, and nothing upstream was run behind the person's back"


def test_the_extract_features_command_runs_only_stage_s0(tmp_path, capsys):
    code, out, _ = cli(capsys, "extract-features", "--run-dir", tmp_path / "r", "--config", CONFIG, "--json")
    payload = json.loads(out)
    assert code == 0 and payload["exit_code"] == 0 and [r["stage"] for r in payload["stages"]] == ["S0"]
    assert RunLayout(tmp_path / "r").summary() == {**{s: "PENDING" for s in STAGE_ORDER}, "S0": "DONE"}


def test_signal_handlers_are_restored_after_a_command(tmp_path, capsys):
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    assert main(["extract-features", "--run-dir", str(tmp_path / "r"), "--config", str(CONFIG)]) == 0
    capsys.readouterr()
    assert {s: signal.getsignal(s) for s in before} == before, "a CLI run inside a test process or a notebook must not leave its handlers behind"


def test_a_keyboard_interrupt_is_reported_as_interrupted_with_exit_130(tmp_path, capsys, monkeypatch):
    from rhan.orchestration.runner import PipelineRunner

    def boom(self, *a, **k):
        raise KeyboardInterrupt("second signal 15: aborting without a clean pause")
    monkeypatch.setattr(PipelineRunner, "run_all", boom)
    code, out, err = cli(capsys, "train", "--run-dir", tmp_path / "r", "--config", CONFIG)
    assert code == 130 and "INTERRUPTED" in err and "resume" in err and "Traceback" not in err


# ------------------------------------------------------------------------------------------------------------------ pause and resume
def test_a_session_limit_pauses_with_exit_75_and_resume_reproduces_the_uninterrupted_result_exactly(s0s1, s0s1_copy, capsys):
    truncate_from(s0s1_copy, "S1")
    code, out, _ = cli(capsys, "train", "--run-dir", s0s1_copy, "--config", CONFIG, "--seed", "7", "--name", "cli-run", "--stages", "S1", "--max-session-hours", "0.0001")
    assert code == 75 and "PAUSED" in out and f"resume --run-dir {s0s1_copy}" in out and "nothing is lost" in out
    layout = RunLayout(s0s1_copy)
    assert layout.summary()["S1"] == "PAUSED" and layout.load_manifest("S1")["status"] == "PAUSED"
    code, out, _ = cli(capsys, "status", "--run-dir", s0s1_copy, "--json")
    assert code == 0 and {r["stage"]: r["status"] for r in json.loads(out)["stages"]}["S1"] == "PAUSED"
    code, out, _ = cli(capsys, "resume", "--run-dir", s0s1_copy, "--upto", "S1", "--max-session-hours", "100")
    assert code == 0 and layout.summary()["S1"] == "DONE"
    paused, straight = layout.load_manifest("S1"), RunLayout(s0s1.dir).load_manifest("S1")
    assert paused["outputs"] == straight["outputs"], "a paused-and-resumed S1 must have byte-identical outputs to one that ran straight through"
    assert paused["resumed"] is True and straight["resumed"] is False
    assert verify_run_dir(s0s1_copy)["ok"]


def test_the_session_limit_applies_to_this_invocation_only_and_never_changes_the_experiment(s0s1_copy, capsys):
    ident = RunConfig.from_run_dir(s0s1_copy).identity_hash()
    truncate_from(s0s1_copy, "S1")
    cli(capsys, "train", "--run-dir", s0s1_copy, "--config", CONFIG, "--seed", "7", "--name", "cli-run", "--stages", "S1", "--max-session-hours", "0.0001")
    assert read_json(s0s1_copy / "RUN.json")["config_hash"] == ident, "max_session_seconds is a runtime field: pausing does not make a different run"


# ------------------------------------------------------------------------------------------------------------------ validate
def test_validate_audits_the_run_and_writes_one_report_per_gate(smoke_copy, capsys):
    code, out, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--json")
    payload = json.loads(out)
    gates = RunLayout(smoke_copy.dir).gates_dir
    assert code == 0 and payload["audit"]["ok"] and payload["violated"] == []
    assert set(payload["gates"]) == {f"G{i}" for i in range(13)} and payload["gates"]["G10"] == "BLOCKED" and payload["gates"]["G11"] == "BLOCKED" and payload["gates"]["G12"] == "BLOCKED" and payload["gates"]["G0"] == "PASS"
    assert {p.name for p in gates.glob("G*.json")} == {f"G{i}.json" for i in range(13)} and (gates / "SUMMARY.json").exists() and (gates / "GATES.md").exists()
    assert all(read_json(p)["report"]["counts_as_evidence"] is False for p in gates.glob("G*.json")), "a smoke run can never produce evidence"
    code, out, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir)
    assert "run audit: OK" in out and "counts_as_evidence = False" in out and "BLOCKED" in out


def test_strict_validation_exits_2_unless_every_gate_passes(smoke_copy, capsys):
    code, _, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--strict")
    assert code == 2


def test_validate_of_a_tampered_run_fails_with_exit_1_and_says_what(smoke_copy, capsys):
    victim = RunLayout(smoke_copy.dir).stage_dir("S3") / "calibrator.json"
    victim.write_text(victim.read_text() + " ")
    code, out, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir)
    assert code == 1 and "run audit: PROBLEMS" in out and "calibrator.json" in out


def test_the_spec_template_proposes_no_threshold_and_cannot_be_frozen_unfilled(smoke_copy, capsys, tmp_path):
    code, _, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--template")
    template = read_json(RunLayout(smoke_copy.dir).gates_dir / "spec_template.json")
    assert code == 0 and "G10" in template and "G0" not in template, "gates without criteria have nothing to freeze"
    for gid, t in template.items():
        assert set(t["thresholds"]) == set(t["criteria"]) and all(v is None for v in t["thresholds"].values()), gid
        assert t["min_clusters"] is None and "<id>" in t["derivation"], "the template must not pre-fill what the researcher has to decide"
        assert all("dev_measurement" in c and c["op"] in ("<=", ">=") for c in t["criteria"].values()), gid
    unfilled = tmp_path / "unfilled.json"
    unfilled.write_text(json.dumps(template))
    code, _, err = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--specs", unfilled)
    assert code == 2 and err.startswith("BLOCKED:"), "an unfilled template must not freeze anything"


def test_a_filled_template_changes_the_verdicts_but_a_smoke_run_still_produces_no_evidence(smoke_copy, capsys, tmp_path):
    cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--template")
    template = read_json(RunLayout(smoke_copy.dir).gates_dir / "spec_template.json")
    filled = {gid: {"thresholds": {m: (1e6 if c["op"] == "<=" else -1e6) for m, c in t["criteria"].items()}, "min_clusters": 2, "derivation": "preregistered:test-mechanics"}
              for gid, t in template.items()}
    specs = tmp_path / "frozen.json"
    specs.write_text(json.dumps(filled))
    code, out, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--specs", specs, "--json")
    statuses = json.loads(out)["gates"]
    assert code == 0 and statuses["G10"] == "BLOCKED" and statuses["G1"] == "BLOCKED", "G10 (Stage 1B conformance) and G1 (feature parity) stay blocked by the open blockers"
    assert statuses["G3"] == "BLOCKED", "a development certificate is not a final-test certificate"
    passed = [g for g, s in statuses.items() if s == "PASS" and g != "G0"]
    assert passed, "with lenient frozen thresholds the mechanics produce verdicts for the gates that can be evaluated"
    for gid in passed:
        rep = read_json(RunLayout(smoke_copy.dir).gates_dir / f"{gid}.json")["report"]
        assert rep["scope"] == "smoke" and rep["counts_as_evidence"] is False, f"{gid}: a mechanics-only spec on a smoke run must never count as evidence"


@pytest.mark.parametrize("content,message", [(None, "cannot read the gate spec file"), ("{not json", "is not valid JSON"), ("[1, 2]", "expected a JSON object"),
                                              ('{"G99": {}}', "unknown gate id(s)"), ('{"G2": [1]}', "spec entry must be an object"), ('{"G2": {}}', "spec entry needs"),
                                              ('{"G2": {"thresholds": {"x": 1}, "min_clusters": 5, "derivation": "dev-derived:t"}}', "exactly"),
                                              ('{"G10": {"thresholds": {"paired_nll_vs_best_conventional_baseline": "high", "selective_risk_at_target_coverage": 1}, '
                                               '"min_clusters": 2, "derivation": "preregistered:t"}}', "")])
def test_a_bad_spec_file_is_a_blocked_error_for_validate_and_for_evaluate(content, message, smoke_copy, capsys, tmp_path):
    spec = tmp_path / "spec.json"
    if content is not None:
        spec.write_text(content)
    for command in (["validate"], ["evaluate", "--partition", "test", "--confirm-single-look"]):
        code, _, err = cli(capsys, *command, "--run-dir", smoke_copy.dir, "--specs", spec)
        assert code == 2 and err.startswith("BLOCKED:") and message in err and "Traceback" not in err, (command, err[-300:])
    assert not (smoke_copy.dir / "vault").exists()


def test_a_blocker_declared_resolved_is_recorded_everywhere_and_does_not_by_itself_pass_a_gate(smoke_copy, capsys):
    code, out, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--resolved", "B-001", "--resolved", "B-009", "--json")
    gates = RunLayout(smoke_copy.dir).gates_dir
    assert code == 0 and json.loads(out)["gates"]["G10"] == "BLOCKED", "the Stage 1B conformance invariant is still unevaluated: a declaration cannot test anything"
    summary = read_json(gates / "SUMMARY.json")
    assert summary["declared_resolved"] == ["B-001", "B-009"] and "B-001" not in summary["open_blockers"] and "B-002" in summary["open_blockers"]
    md = (gates / "GATES.md").read_text()
    open_part, declared_part = md.split("## Declared resolved by the operator (NOT verified by this tool)")
    assert "- B-001:" not in open_part.split("## Open blockers")[1] and "- B-002:" in open_part and "- B-001:" in declared_part and "- B-009:" in declared_part
    for gid in ("G1", "G10"):
        notes = read_json(gates / f"{gid}.json")["report"]["notes"]
        assert any("declared resolved by the operator (NOT verified by this tool): B-001, B-009" in n for n in notes), gid
    code, _, _ = cli(capsys, "validate", "--run-dir", smoke_copy.dir)
    assert code == 0 and read_json(gates / "SUMMARY.json")["declared_resolved"] == [], "declarations belong to one invocation: they are not remembered"
    code, _, err = cli(capsys, "validate", "--run-dir", smoke_copy.dir, "--resolved", "B-999")
    assert code == 2 and "unknown blocker id(s) ['B-999']" in err and "Traceback" not in err


# ------------------------------------------------------------------------------------------------------------------ evaluate
def test_evaluate_on_dev_through_the_command_line(smoke_copy, capsys):
    code, out, _ = cli(capsys, "evaluate", "--run-dir", smoke_copy.dir, "--partition", "dev", "--sequences", "4", "--max-views", "3", "--budget", "3.0", "--tag", "cli", "--json")
    res = json.loads(out)
    assert code == 0 and res["partition"] == "dev" and res["n_sequences"] == 4 and res["counts_as_evidence"] is False and res["scope"] == "smoke"
    assert (smoke_copy.dir / "evaluation" / "cli" / "evaluation.json").exists() and not (smoke_copy.dir / "vault").exists()
    code, out, _ = cli(capsys, "evaluate", "--run-dir", smoke_copy.dir, "--sequences", "4", "--max-views", "3", "--budget", "3.0", "--tag", "text")
    assert code == 0 and "evaluation of the integrated system on dev (4 sequences)" in out and "counts_as_evidence = False" in out


def test_every_way_of_asking_for_test_wrongly_is_refused_before_the_vault_opens(smoke_copy, capsys, tmp_path):
    run = smoke_copy.dir
    code, _, err = cli(capsys, "evaluate", "--run-dir", run, "--partition", "test", "--confirm-single-look")
    assert code == 2 and "G10 spec is not frozen" in err
    code, _, err = cli(capsys, "evaluate", "--run-dir", run, "--partition", "test", "--specs", g10_spec_file(tmp_path))
    assert code == 2 and "ONE look" in err
    with pytest.raises(SystemExit):
        main(["evaluate", "--run-dir", str(run), "--partition", "validation"])
    capsys.readouterr()
    assert not (run / "vault").exists()


def test_one_look_at_test_is_allowed_and_the_second_is_refused_with_exit_2(smoke_copy, capsys, tmp_path):
    spec = g10_spec_file(tmp_path)
    code, out, _ = cli(capsys, "evaluate", "--run-dir", smoke_copy.dir, "--partition", "test", "--specs", spec, "--confirm-single-look", "--who", "cli-test", "--json")
    res = json.loads(out)
    assert code == 0 and res["partition"] == "test" and res["scope"] == "smoke" and res["counts_as_evidence"] is False
    code, _, err = cli(capsys, "evaluate", "--run-dir", smoke_copy.dir, "--partition", "test", "--specs", spec, "--confirm-single-look")
    assert code == 2 and "already been looked at" in err


# ------------------------------------------------------------------------------------------------------------------ audit-data and preflight
def test_audit_data_writes_the_preview_and_its_partition_is_the_one_stage_s0_records(smoke_run, tmp_path, capsys):
    code, out, _ = cli(capsys, "audit-data", "--config", CONFIG, "--run-dir", tmp_path / "r", "--json")
    rep = json.loads(out)
    assert code == 0 and rep["passed"] and rep["dataset_id"] == "synthetic" and rep["issues"] == []
    assert rep["partition_hash"] == read_json(smoke_run.dir / "stages" / "S0_features" / "splits.json")["partition_hash"]
    assert read_json(tmp_path / "r" / "audit" / "preaudit.json")["partition_hash"] == rep["partition_hash"]
    assert not (tmp_path / "r" / "RUN.json").exists(), "an audit is not a run"
    code, out, _ = cli(capsys, "audit-data", "--config", CONFIG)
    assert code == 0 and "PASSED" in out and "raw images are never uploaded" in out


def test_audit_data_fails_with_exit_2_when_the_data_cannot_be_split_soundly(capsys):
    code, out, _ = cli(capsys, "audit-data", "--config", CONFIG, "--set", "data.seqs_per_class=1")
    assert code == 2 and "FAILED" in out and "ISSUE" in out


def test_preflight_passes_on_a_cpu_for_the_smoke_config_and_fails_when_the_gpus_expected_are_missing(tmp_path, capsys):
    code, out, _ = cli(capsys, "preflight", "--config", CONFIG, "--run-dir", tmp_path / "r", "--no-gpu-smoke", "--json")
    rep = json.loads(out)
    assert code == 0 and rep["ok"] and {c["name"] for c in rep["checks"]} >= {"python", "package:torch", "gpu", "disk", "scope", "data", "upload_rights", "open_blockers"}
    scope = next(c for c in rep["checks"] if c["name"] == "scope")
    assert scope["status"] == "WARN" and "plumbing only" in scope["detail"], "preflight must say what a smoke run is worth"
    code, out, _ = cli(capsys, "preflight", "--config", CONFIG, "--no-gpu-smoke", "--expect-gpus", "2")
    assert code == 2 and "FAIL  gpu" in out and "2 expected" in out
    assert not (tmp_path / "r" / "RUN.json").exists(), "preflight never creates a run"


# ------------------------------------------------------------------------------------------------------------------ export and verify
def test_export_and_verify_through_the_command_line(smoke_copy, tmp_path, capsys):
    out_dir = tmp_path / "bundle"
    code, out, _ = cli(capsys, "export", "--run-dir", smoke_copy.dir, "--out", out_dir, "--archive", "--json")
    res = json.loads(out)
    assert code == 0 and res["n_files"] > 20 and Path(res["archive"]).name == "bundle.tar.gz" and len(res["manifest_sha256"]) == 64
    assert "training-state" in res["withheld"] and verify_bundle(out_dir)["ok"]
    code, out, _ = cli(capsys, "verify-artifacts", "--target", out_dir, "--expect-sha256", res["manifest_sha256"])
    assert code == 0 and "verify bundle" in out and "OK" in out
    code, out, _ = cli(capsys, "verify-artifacts", "--target", out_dir, "--expect-sha256", "0" * 64)
    assert code == 1 and "FAILED" in out and "expected hash" in out
    code, out, _ = cli(capsys, "verify-artifacts", "--target", res["archive"])
    assert code == 0 and "verify archive" in out
    code, out, _ = cli(capsys, "verify-artifacts", "--run-dir", smoke_copy.dir)
    assert code == 0 and "verify run" in out
    (out_dir / "files" / "RUN.json").write_text("{}")
    code, out, _ = cli(capsys, "verify-artifacts", "--target", out_dir)
    assert code == 1 and "hash mismatch: files/RUN.json" in out


def test_export_text_output_shows_the_full_manifest_hash_to_record(smoke_copy, tmp_path, capsys):
    code, out, _ = cli(capsys, "export", "--run-dir", smoke_copy.dir, "--out", tmp_path / "b", "--archive")
    lines = out.splitlines()
    h = next(ln for ln in lines if "MANIFEST.sha256 hash" in ln).split()[-1]
    assert code == 0 and len(h) == 64 and h == sha256_file(tmp_path / "b" / "MANIFEST.sha256"), "the printed hash is the manifest's, in full"
    assert any(ln.strip().startswith("WITHHELD training-state") for ln in lines) and any("archive:" in ln and "sha256" in ln for ln in lines)


def test_export_default_location_and_refusals(smoke_copy, tmp_path, capsys):
    code, out, _ = cli(capsys, "export", "--run-dir", smoke_copy.dir)
    made = list((smoke_copy.dir / "export").iterdir())
    assert code == 0 and len(made) == 1 and made[0].name.startswith("rhan-smoke-integrated-") and verify_bundle(made[0])["ok"]
    code, _, err = cli(capsys, "export", "--run-dir", smoke_copy.dir, "--categories", "metrics,bogus", "--out", tmp_path / "x")
    assert code == 1 and "unknown export categories" in err and not (tmp_path / "x").exists()
    code, _, err = cli(capsys, "export", "--run-dir", tmp_path, "--out", tmp_path / "y")
    assert code == 1 and "not a run directory" in err
    victim = RunLayout(smoke_copy.dir).stage_dir("S3") / "calibrator.json"
    victim.write_text(victim.read_text() + " ")
    code, _, err = cli(capsys, "export", "--run-dir", smoke_copy.dir, "--out", tmp_path / "z")
    assert code == 1 and "fails its own audit" in err and not (tmp_path / "z").exists()
    code, out, _ = cli(capsys, "export", "--run-dir", smoke_copy.dir, "--out", tmp_path / "z", "--allow-failed-audit")
    assert code == 0 and read_json(tmp_path / "z" / "EXPORT.json")["source_audit"]["ok"] is False


def test_verify_artifacts_needs_something_to_verify(tmp_path, capsys):
    code, _, err = cli(capsys, "verify-artifacts")
    assert code == 2 and "give --target" in err
    code, out, _ = cli(capsys, "verify-artifacts", "--target", tmp_path)
    assert code == 1 and "neither an export bundle" in out


# ------------------------------------------------------------------------------------------------------------------ entry points
def python_cli(*argv, **kw):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    return subprocess.Popen([sys.executable, "-m", "rhan.orchestration.cli", *map(str, argv)], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, **kw)


def test_the_module_entry_point_runs_and_exit_codes_reach_the_shell(tmp_path):
    p = python_cli("blockers", "--json")
    out, _ = p.communicate(timeout=300)
    assert p.returncode == 0 and "B-001" in json.loads(out)
    p = python_cli("status", "--run-dir", tmp_path / "nothing")
    out, err = p.communicate(timeout=300)
    assert p.returncode == 2 and err.startswith("BLOCKED:")
    p = python_cli()
    _, err = p.communicate(timeout=300)
    assert p.returncode == 2 and "usage" in err.lower()


def test_the_installed_console_script_points_at_a_callable_main():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    target = meta["project"]["scripts"]["rhan"]
    module, func = target.split(":")
    import importlib
    assert callable(getattr(importlib.import_module(module), func)) and func == "main"


# ------------------------------------------------------------------------------------------------------------------ real signals and real kills
def wait_for(predicate, proc, timeout=240.0, what="the condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if predicate():
            return
        if proc.poll() is not None:
            out, err = proc.communicate()
            pytest.fail(f"the process ended ({proc.returncode}) before {what}:\n{out[-600:]}\n{err[-600:]}")
        time.sleep(0.2)
    pytest.fail(f"timed out waiting for {what}")


@pytest.fixture
def long_s1_run(tmp_path, capsys):
    """S0 done, S1 configured to run for far longer than any test: a stage that is reliably 'in the middle of training' when the test acts."""
    run = tmp_path / "run"
    assert main(["extract-features", "--run-dir", str(run), "--config", str(CONFIG), *LONG]) == 0
    capsys.readouterr()
    return run


def start_long_s1(run):
    return python_cli("train", "--run-dir", run, "--config", CONFIG, *LONG, "--stages", "S1")


def checkpoints(run):
    return sorted((Path(run) / "stages" / "S1_semantic_head").rglob("rolling_*.pt"))


def last_checkpoint_step(run):
    verified = [p for p in checkpoints(run) if p.with_name(p.name + ".sha256").exists()]
    return int(verified[-1].stem.split("_")[1])


def pause_at_once(capsys, run):
    """A new session with no time left: S1 must load what the interruption left behind and pause on its first poll."""
    return cli(capsys, "train", "--run-dir", run, "--config", CONFIG, *LONG, "--stages", "S1", "--max-session-hours", "0.0001")


def test_sigterm_during_training_pauses_cleanly_with_exit_75_and_the_run_resumes(long_s1_run, capsys):
    run = long_s1_run
    proc = start_long_s1(run)
    try:
        wait_for(lambda: len(checkpoints(run)) >= 1, proc, what="the first checkpoint of S1")
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=240)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 75, (out[-600:], err[-600:])
    assert "PAUSED" in out and "signal 15" in out and f"resume --run-dir {run}" in out
    layout = RunLayout(run)
    manifest = layout.load_manifest("S1")
    assert layout.status("S1") == StageStatus.PAUSED and manifest["status"] == "PAUSED" and manifest["session"]["stop_reason"] == "signal 15"
    step = manifest["metrics"]["step"]
    assert step >= 1 and checkpoints(run) and verify_run_dir(run)["ok"], "a paused run is a consistent run"
    assert last_checkpoint_step(run) == step, "the clean pause wrote a checkpoint AT the step it stopped on: nothing is replayed"
    code, out, _ = pause_at_once(capsys, run)
    again = layout.load_manifest("S1")
    assert code == 75 and again["status"] == "PAUSED" and again["resumed"] is True
    assert step <= again["metrics"]["step"] <= step + 1, "the new session continued from that step (a session finishes the step in progress before it checks the clock)"


def test_a_killed_process_leaves_a_run_that_still_resumes(long_s1_run, capsys):
    run = long_s1_run
    proc = start_long_s1(run)
    try:
        wait_for(lambda: len(checkpoints(run)) >= 1, proc, what="the first checkpoint of S1")
        proc.kill()                                                                         # SIGKILL: no handler, no manifest update, no clean pause
        proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == -signal.SIGKILL
    layout = RunLayout(run)
    assert layout.load_manifest("S1")["status"] == "RUNNING", "the manifest says what was true when the process died: it was running"
    code, out, _ = cli(capsys, "status", "--run-dir", run)
    assert code == 0 and "RUNNING" in out
    assert verify_run_dir(run)["ok"], "an interrupted run is not a corrupt run"
    saved = last_checkpoint_step(run)
    assert saved >= 1
    code, out, _ = pause_at_once(capsys, run)
    again = layout.load_manifest("S1")
    assert code == 75 and again["status"] == "PAUSED" and again["resumed"] is True
    assert saved <= again["metrics"]["step"] <= saved + 1, "a killed stage resumes from its last checkpoint: it neither restarts from 0 nor skips the steps after it"


def test_a_session_that_ends_between_stages_exits_75_and_never_0_while_work_remains(s0s1_copy, smoke_copy, capsys):
    """Otherwise a loop that relaunches `resume` until it exits 0 would stop after the session's last stage and call an unfinished pipeline complete."""
    code, out, _ = cli(capsys, "resume", "--run-dir", s0s1_copy, "--max-session-hours", "0.0001")
    assert code == 75 and "not started: session time budget reached" in out and "PAUSED (session time budget reached): run `resume --run-dir" in out
    assert RunLayout(s0s1_copy).summary()["S2"] == "PENDING"
    code, out, _ = cli(capsys, "resume", "--run-dir", smoke_copy.dir, "--max-session-hours", "0.0001")
    assert code == 0 and "not started" not in out, "nothing left to do is exit 0, however little time the session has"


def test_a_second_signal_aborts_a_process_that_never_reaches_a_step_boundary(tmp_path):
    script = tmp_path / "stubborn.py"
    script.write_text("import sys, time\nfrom rhan.training.session import SessionManager\n"
                      "s = SessionManager(); s.install_signal_handlers()\nprint('ready', flush=True)\n"
                      "try:\n    while True:\n        time.sleep(0.01)          # a stage stuck inside one long step: it never polls should_stop()\n"
                      "except KeyboardInterrupt as e:\n    print('aborted:', e, flush=True)\n    sys.exit(3)\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    p = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        p.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        assert p.poll() is None, "the FIRST signal only asks for a clean stop: a process that never polls keeps running"
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 3 and "second signal 15" in out
