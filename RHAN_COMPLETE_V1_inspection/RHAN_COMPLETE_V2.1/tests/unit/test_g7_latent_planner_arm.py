"""Verdict logic for the G7 latent-planner arm uses the conservative CI bound."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import g7_latent_planner_arm as g7  # noqa: E402


def test_straddling_interval_is_inconclusive():
    # interval straddles the threshold -> INCONCLUSIVE, not PASS
    assert g7.conservative_verdict("<=", 0.0, 1.0, 0.5) == "INCONCLUSIVE"
    assert g7.conservative_verdict(">=", -1.0, 1.0, 0.0) == "INCONCLUSIVE"


def test_conservative_bounds():
    assert g7.conservative_verdict("<=", 0.0, 0.4, 0.5) == "PASS"   # upper bound <= threshold
    assert g7.conservative_verdict("<=", 0.6, 1.0, 0.5) == "FAIL"    # lower bound > threshold
    assert g7.conservative_verdict(">=", 0.6, 1.0, 0.5) == "PASS"    # lower bound >= threshold
    assert g7.conservative_verdict(">=", 0.0, 0.4, 0.5) == "FAIL"    # upper bound < threshold


def test_derive_from_saved_report():
    # The same interval shape as the S7 replay report: conservative bounds must give
    # INCONCLUSIVE when an interval straddles its threshold, and FAIL when it stays on the wrong side.
    data = {
        "thresholds": {
            "paired_nll_vs_random": -0.01,
            "paired_nll_vs_greedy_ig": -0.005,
            "information_per_observation_gain": 0.0,
        },
        "nll_rand": {"estimate": -0.0245, "lo": -0.0746, "hi": 0.0213},
        "nll_greedy": {"estimate": 0.0226, "lo": -0.0124, "hi": 0.0641},
        "ipo_gain": {"estimate": -0.0398, "lo": -0.0526, "hi": -0.0272},
    }
    v = g7.derive_verdicts(data)
    assert v["paired_nll_vs_random"] == "INCONCLUSIVE"
    assert v["paired_nll_vs_greedy_ig"] == "INCONCLUSIVE"
    assert v["information_per_observation_gain"] == "FAIL"