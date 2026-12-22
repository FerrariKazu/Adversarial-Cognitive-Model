"""Tests for scripts/make_results_table.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.make_results_table import build_table, main


def _make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "gates").mkdir(parents=True)
    (run / "evaluation" / "g8_enforced-x").mkdir(parents=True)
    (run / "RUN.json").write_text(json.dumps({"config_hash": "deadbeef"}), encoding="utf-8")
    gate = {
        "report": {
            "gate_id": "G0",
            "status": "PASS",
            "scope": "development",
            "n_clusters": 4,
            "counts_as_evidence": False,
            "evaluated_at": "2026-12-22T00:00:00",
            "reasons": ["ok"],
            "criteria": [
                {"metric": "m", "op": ">=", "threshold": 1.0,
                 "ci": {"estimate": 1.0, "lo": 1.0, "hi": 1.0, "n_clusters": 4, "level": 0.95},
                 "result": "met"}
            ],
        }
    }
    (run / "gates" / "G0.json").write_text(json.dumps(gate), encoding="utf-8")
    g8 = {
        "exploratory": True,
        "models": {
            "SmolLM3-3B": {
                "criteria": [{"name": "nll", "bound": 0.03, "limit": 0.05, "met": True, "estimate": 0.002}],
                "episodes": 305,
                "episodes_needed_for_80pct_power": 307.0,
                "exploratory": True,
                "fallback_rate": 0.0,
                "verdict": "NONINFERIOR",
                "power_if_equal": 0.82,
            }
        },
    }
    (run / "evaluation" / "g8_enforced-x" / "g8_summary.json").write_text(json.dumps(g8), encoding="utf-8")
    return run


def test_build_table_contains_key_fields(tmp_path):
    run = _make_run(tmp_path)
    text = build_table(run)
    assert "development scope, counts_as_evidence=False" in text
    assert "G0" in text
    assert "PASS" in text
    assert "deadbeef" in text
    assert "NONINFERIOR" in text


def test_main_writes_out_file(tmp_path):
    run = _make_run(tmp_path)
    out = tmp_path / "out.md"
    rc = main([str(run), "--out", str(out)])
    assert rc == 0
    assert out.read_text(encoding="utf-8").startswith("# Results table")


def test_main_missing_run_dir(tmp_path):
    rc = main([str(tmp_path / "nope")])
    assert rc == 1
