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
