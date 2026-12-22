"""Tests for scripts/demo_dev.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.demo_dev import main, run_demo


def _replay_doc():
    return {
        "format": "rhan-replay/1",
        "badge": "REPLAY",
        "title": "t",
        "scope": "development",
        "classes": ["widget", "gadget", "bracket"],
        "budget": 5.0,
        "steps": [
            {"k": 0, "belief": [0.5, 0.3, 0.2], "top": "widget", "p_top": 0.5, "spent": 0.5,
             "contradiction": None, "open_set": None, "n_eff": 2.5},
            {"k": 1, "belief": [0.7, 0.2, 0.1], "top": "widget", "p_top": 0.7, "spent": 1.25,
             "contradiction": None, "open_set": None, "n_eff": 3.0},
        ],
        "final": {"decision": "ACCEPT", "accepted_class": "widget", "reasons": [], "spent": 1.25,
                  "ledger_head": "a" * 64, "belief_hash": "b" * 32},
        "ledger": {"head": "a" * 64, "count": 2, "genesis": "0" * 64, "entries": []},
        "reliability": "UNVALIDATED",
        "preregistration_status": "none",
    }


def _make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "traces").mkdir(parents=True)
    (run / "traces" / "seq1.json").write_text(json.dumps(_replay_doc()), encoding="utf-8")
    return run


def test_run_demo_no_model(tmp_path, capsys):
    run = _make_run(tmp_path)
    rc = run_demo(run, 1, None, True)
    assert rc == 0
    out = capsys.readouterr().out
    assert "development scope: nothing here is a validated result" in out
    assert "decision: ACCEPT" in out
    assert "PASSED CHECKER" in out or "USED FALLBACK TEMPLATE" in out


def test_main_missing_run_dir(tmp_path):
    rc = main(["--run-dir", str(tmp_path / "nope"), "--sequences", "1"])
    assert rc == 1


def test_facts_from_a_real_format_session_trace_use_recorded_values_only():
    """``rhan-trace/1`` traces (what the integrated stage writes) store the top class, not the full belief."""
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("demo_dev", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "demo_dev.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = {"format": "rhan-trace/1", "spent": 1.5,
           "evidence": [{"frame_id": 50}, {"frame_id": 38}],
           "snapshots": [{"decision": "REQUEST_EVIDENCE", "top_class": "ball", "p_top": 0.5, "n_eff": 1.0},
                         {"decision": "ACCEPT", "top_class": "ball", "p_top": 0.78, "n_eff": 1.58, "reasons": [], "reliability": "UNVALIDATED"}],
           "ledger": {"head": "abc", "count": 4}}
    facts = mod.facts_from_trace(doc, ["ball", "apple"])
    assert facts.decision == "ACCEPT" and facts.accepted_class == "ball" and facts.top_class == "ball"
    assert facts.belief == {"ball": 0.78}                      # only the recorded value; no invented vector
    assert facts.views_taken == 2 and facts.ledger_count == 4 and facts.class_names == ["ball", "apple"]
    assert mod._obs_order(doc) == "50, 38"
    # a withheld decision carries its reasons and no accepted class
    doc["snapshots"][-1].update({"decision": "ABSTAIN", "reasons": ["n_eff 1.00 < 1.5"]})
    f2 = mod.facts_from_trace(doc, [])
    assert f2.accepted_class is None and f2.abstain_reasons == ["n_eff 1.00 < 1.5"]
