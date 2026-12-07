"""Kaggle sessions end to end on the smoke pipeline: pause inside a stage, seal, "attach the output" as a different directory, restore, resume.

The claim under test is the one the whole Kaggle layer exists for: a run cut in the middle of a stage by the end of a session, handed over through
``seal`` / ``restore`` into a different directory, and resumed there ends with exactly the stage manifests (digests of every output) of the same run done
in one go.  Nothing here claims anything about Kaggle itself (no Kaggle machine is available): the "attached output" is a second directory.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pipeline_support import StopAfter, truncate_from

from rhan.kaggle import session_manager as SM
from rhan.kaggle.checkpoint_manager import STATE_DIR, load_state, restore, verify_state
from rhan.kaggle.checkpoint_manager import main as ckpt_main
from rhan.orchestration.cli import EXIT_DONE, EXIT_PAUSED
from rhan.orchestration.context import STAGE_ORDER, RunLayout
from rhan.orchestration.export import classify, verify_run_dir
from rhan.orchestration.runner import PipelineRunner

ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = ROOT / "configs" / "integrated" / "smoke_cpu.yaml"


def stopping(n):
    """A runner whose session asks for a stop after ``n`` polls (a pause in the middle of a stage, independent of the clock)."""
    def make(run_dir, cfg, store=None, verbose=False, session=None):
        return PipelineRunner(run_dir, cfg, store=store, verbose=verbose, session=StopAfter(n=n))
    return make


def place(smoke_run, base: Path, truncate_at=None):
    """A copy of the finished smoke run at ``<base>/rhan_runs/x`` (optionally cut back to just before a stage)."""
    run = smoke_run.copy_to(base / "rhan_runs" / "x")
    if truncate_at:
        truncate_from(run.dir, truncate_at)
    return run


def digests(run_dir):
    lay = RunLayout(run_dir)
    return {s: (lay.load_manifest(s) or {}).get("digest") for s in STAGE_ORDER}


# ---------------------------------------------------------------------------------------------------------------------- the whole hand-over
def test_a_run_cut_inside_a_stage_is_handed_over_and_finishes_with_the_uninterrupted_result(smoke_run, tmp_path):
    ref = digests(smoke_run.dir)
    w1, w2 = tmp_path / "session1" / "working", tmp_path / "session2" / "working"
    run1 = place(smoke_run, w1, truncate_at="S5")

    out1 = SM.run_session(run1.dir, run1.cfg, runner_cls=stopping(300), base=w1, hours=1, safety_minutes=1, install_signals=False)
    assert out1.exit_code == EXIT_PAUSED and out1.session == 1 and out1.seal_error == ""
    assert out1.action["action"] == "resume" and out1.action["stages"]["S5"] == "PAUSED" and out1.action["stages"]["S4"] == "DONE"
    assert [(r["event"], r.get("exit_code")) for r in SM.read_sessions(run1.dir)] == [("begin", None), ("end", EXIT_PAUSED)]
    st1 = load_state(out1.seal.state_file)
    assert st1["session_index"] == 1 and st1["stages"]["S5"] == "PAUSED" and st1["run_dir"] == "rhan_runs/x" and out1.seal.n_files > 50
    assert any("/ckpt" in e["path"] for e in st1["files"]), "the interrupted stage's rolling checkpoint must be part of the hand-over"

    assert verify_state(w1, st1)["ok"], "the run changed after it was sealed (the session record must be closed BEFORE the seal hashes it)"

    rep = restore(w1, w2)                                                                       # session 2 starts: the previous output is attached; restore, then resume
    assert rep.copied == st1["n_files"] and rep.run_dir == w2 / "rhan_runs" / "x"
    assert RunLayout(rep.run_dir).status("S5").value == "PAUSED"                                  # the restored run is exactly as paused as the sealed one
    assert SM.next_action(rep.run_dir)["action"] == "resume"

    out2 = SM.run_session(rep.run_dir, run1.cfg, base=w2, hours=1, safety_minutes=1, install_signals=False)
    assert out2.exit_code == EXIT_DONE and out2.session == 2 and out2.action["action"] == "done"
    assert digests(rep.run_dir) == ref, "a run resumed in another directory must end with the manifests of the uninterrupted run"
    assert RunLayout(rep.run_dir).load_manifest("S5")["resumed"] is True, "S5 must continue from the carried checkpoint, not start over"
    assert verify_run_dir(rep.run_dir)["ok"]
    assert [(r["event"], r["session"]) for r in SM.read_sessions(rep.run_dir)] == [("begin", 1), ("end", 1), ("begin", 2), ("end", 2)]
    st2 = load_state(out2.seal.state_file)
    assert st2["session_index"] == 2 and set(st2["stages"].values()) == {"DONE"} and verify_state(w2, st2)["ok"]
    assert out2.seal.state_file.parent == w2 / STATE_DIR and out2.seal.state_file.exists()
    md = SM.write_session_summary(rep.run_dir).read_text()
    assert md.count("\n| ") >= 2 and "75" in md


def test_a_session_budget_that_runs_out_pauses_the_run_by_itself(smoke_run, tmp_path):
    w = tmp_path / "working"
    run = place(smoke_run, w, truncate_at="S5")
    out = SM.run_session(run.dir, run.cfg, hours=0.0001, safety_minutes=0, base=w, install_signals=False)     # 0.36 s of budget
    assert out.exit_code == EXIT_PAUSED and out.action["stages"]["S5"] == "PAUSED"
    end = [r for r in SM.read_sessions(run.dir) if r["event"] == "end"][0]
    assert end["exit_code"] == EXIT_PAUSED and "budget" in end["reason"] and "budget" in end["note"]
    assert out.seal is not None and load_state(out.seal.state_file)["stages"]["S5"] == "PAUSED"


def test_a_seal_that_cannot_fit_does_not_hide_the_pipelines_own_result(smoke_run, tmp_path):
    w = tmp_path / "working"
    run = place(smoke_run, w, truncate_at="S5")
    out = SM.run_session(run.dir, run.cfg, runner_cls=stopping(40), base=w, seal_cap_gib=1e-9, hours=1, safety_minutes=1, install_signals=False)
    assert out.exit_code == EXIT_PAUSED and out.seal is None and "StorageCapExceeded" in out.seal_error and out.action["action"] == "resume"
    assert not (w / STATE_DIR).exists(), "no state file may describe a hand-over that does not fit"
    assert [r["event"] for r in SM.read_sessions(run.dir)] == ["begin", "end", "seal_failed"]
    assert SM.read_sessions(run.dir)[-1]["error"] == out.seal_error


def test_a_finished_run_is_a_no_op_session_that_still_seals(smoke_run, tmp_path):
    w = tmp_path / "working"
    run = place(smoke_run, w)
    before = digests(run.dir)
    out = SM.run_session(run.dir, run.cfg, base=w, hours=1, safety_minutes=1, install_signals=False)
    assert out.exit_code == EXIT_DONE and all(r.skipped for r in out.results) and digests(run.dir) == before
    assert out.action["action"] == "done" and out.seal is not None and out.seal.n_files > 50
    only = SM.run_session(run.dir, run.cfg, stages=["S1"], hours=1, safety_minutes=1, install_signals=False)
    assert [r.stage_id for r in only.results] == ["S1"] and only.session == 2


# ---------------------------------------------------------------------------------------------------------------------- what to do next
def test_next_action_reads_the_state_of_the_run(smoke_run, tmp_path):
    assert SM.next_action(tmp_path / "nothing")["action"] == "start"
    run = place(smoke_run, tmp_path / "w1")
    assert SM.next_action(run.dir)["action"] == "done"
    truncate_from(run.dir, "S3")
    a = SM.next_action(run.dir)
    assert a["action"] == "resume" and "S3" in a["detail"] and a["stages"]["S2"] == "DONE" and a["stages"]["S3"] == "PENDING"
    mf = RunLayout(run.dir).manifest_path("S2")
    m = json.loads(mf.read_text())
    m["status"] = "FAILED"
    mf.write_text(json.dumps(m))
    a = SM.next_action(run.dir)
    assert a["action"] == "inspect" and "S2" in a["detail"] and "FAILED" in a["detail"]


# ---------------------------------------------------------------------------------------------------------------------- command lines
def test_the_session_command_runs_a_finished_run_and_seals_it(smoke_run, tmp_path, capsys):
    w = tmp_path / "working"
    place(smoke_run, w)
    code = SM.main(["run", "--config", str(SMOKE_CONFIG), "--run-dir", str(w / "rhan_runs" / "x"), "--base", str(w), "--hours", "1", "--safety-minutes", "1"])
    cap = capsys.readouterr()
    out = json.loads(cap.out)
    assert code == EXIT_DONE and out["exit_code"] == 0 and out["session"] == 1 and out["seal"]["n_files"] > 50 and "DONE" in cap.err
    assert list((w / STATE_DIR).glob("*.json"))
    assert SM.main(["next", "--run-dir", str(w / "rhan_runs" / "x")]) == 0 and json.loads(capsys.readouterr().out)["action"] == "done"
    assert SM.main(["summary", "--run-dir", str(w / "rhan_runs" / "x")]) == 0 and Path(capsys.readouterr().out.strip()).name == "sessions.md"


def test_the_checkpoint_command_seals_finds_restores_and_verifies(smoke_run, tmp_path, capsys):
    w1, w2 = tmp_path / "a" / "working", tmp_path / "b" / "working"
    run = place(smoke_run, w1)
    assert ckpt_main(["seal", "--base", str(w1), "--run-dir", str(run.dir)]) == 0
    name = next((w1 / STATE_DIR).glob("*.json")).stem
    capsys.readouterr()
    assert ckpt_main(["find", "--input-root", str(tmp_path)]) == 0 and name in capsys.readouterr().out
    assert ckpt_main(["restore", "--source", str(w1), "--dest", str(w2)]) == 0
    capsys.readouterr()
    assert ckpt_main(["verify", "--base", str(w2), "--run-name", name]) == 0
    (w2 / "rhan_runs" / "x" / "RUN.json").write_text("{}")
    assert ckpt_main(["verify", "--base", str(w2), "--run-name", name]) == 2
    capsys.readouterr()
    assert ckpt_main(["restore", "--source", str(tmp_path / "empty"), "--dest", str(w2)]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_the_wrapper_scripts_start_and_the_kaggle_directory_is_not_a_package():
    assert not (ROOT / "kaggle" / "__init__.py").exists(), "a top-level package named kaggle would shadow Kaggle's own client library (D-023)"
    for name in ("environment_check", "session_manager", "checkpoint_manager", "artifact_storage"):
        r = subprocess.run([sys.executable, str(ROOT / "kaggle" / f"{name}.py"), "--help"], capture_output=True, text=True, timeout=120, cwd="/")
        assert r.returncode == 0 and "usage:" in r.stdout, (name, r.stderr[-400:])


def test_importing_the_package_is_light():
    r = subprocess.run([sys.executable, "-c", "import sys, rhan.kaggle; print('torch' in sys.modules)"], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stderr[-300:]


def test_session_files_have_export_categories_that_are_not_derived_data():
    assert classify("sessions.jsonl")[0] == "logs" and classify("sessions.md")[0] == "logs"
