"""Derive decision thresholds from DEV data instead of asserting them.

``derive_decision_thresholds`` fits ``tau_accept`` (and ``margin_min``) with the fixed-sequence risk-control procedure in
``reliability.selective`` on DEV beliefs; everything it does NOT derive stays at its documented default and is listed in
``DecisionConfig.derived_fields``/``notes``.  The returned config is a proposal to be FROZEN before touching TEST.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ..belief.engine import DecisionConfig
from ..core.hashing import sha256_obj
from ..reliability.selective import select_threshold_for_risk


@dataclass(frozen=True)
class DerivedThresholds:
    decision_cfg: DecisionConfig
    method: str
    data_id: str
    n: int
    target_risk: float
    delta: float
    coverage_at_threshold: Optional[float]
    risk_upper_bound: Optional[float]
    notes: tuple


def derive_decision_thresholds(p_top: np.ndarray, log_margin: np.ndarray, correct: np.ndarray, *, target_risk: float, delta: float,
                               data_id: str, clusters: Optional[Sequence] = None, base: DecisionConfig = DecisionConfig(),
                               hysteresis_gap: float = 0.03) -> DerivedThresholds:
    p_top, log_margin, correct = (np.asarray(a, float) for a in (p_top, log_margin, correct))
    notes: List[str] = ["n_eff_min and accept_with_contradiction are NOT derived (documented defaults)",
                        f"tau_revise = tau_accept + {hysteresis_gap} is a design choice (hysteresis), not derived"]
    sel = select_threshold_for_risk(p_top, correct, target_risk, delta, clusters)
    if sel.threshold is None:
        notes.append("target risk unattainable on DEV with this belief score: abstain-by-default config returned (tau_accept=1.0)")
        cfg = dataclasses.replace(base, tau_accept=1.0, tau_revise=1.0, derived_fields=("tau_accept",),
                                  threshold_provenance=f"dev-derived:{sha256_obj([data_id, 'unattainable'])[:12]}")
        return DerivedThresholds(cfg, "fixed-sequence-clopper-pearson", data_id, len(p_top), target_risk, delta, 0.0, None, tuple(notes))
    keep = p_top >= sel.threshold
    m_sel = select_threshold_for_risk(log_margin[keep], correct[keep], target_risk, delta,
                                      None if clusters is None else np.asarray(clusters)[keep], min_accepted=10)
    margin_min = base.margin_min if m_sel.threshold is None else float(max(m_sel.threshold, 0.0))
    if m_sel.threshold is None:
        notes.append("margin_min not derived (too few accepted items) — default kept")
    derived = ("tau_accept",) if m_sel.threshold is None else ("tau_accept", "margin_min")
    tau = float(sel.threshold)
    tag = sha256_obj([data_id, tau, margin_min, target_risk, delta])[:12]
    cfg = dataclasses.replace(base, tau_accept=tau, tau_revise=min(0.999, tau + hysteresis_gap), margin_min=margin_min,
                              derived_fields=tuple(sorted(set(derived))), threshold_provenance=f"dev-derived:{tag}")
    return DerivedThresholds(cfg, "fixed-sequence-clopper-pearson", data_id, len(p_top), target_risk, delta, sel.coverage,
                             sel.risk_upper_bound, tuple(notes))
