"""Stop rules and the terminal decision (shared by every policy so comparisons are fair)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..belief.engine import DecisionConfig
from ..core.provenance import Decision
from .types import PolicyView


class StopRule:
    name = "stop-rule"

    def __call__(self, view: PolicyView) -> Optional[str]:     # returns a reason to stop, or None
        raise NotImplementedError


class SpendBudget(StopRule):
    """Never stops early: the episode ends when no candidate is affordable."""
    name = "spend-budget"

    def __call__(self, view):
        return None


class ConfidenceStop(StopRule):
    """Stop as soon as the belief would be accepted by the terminal decision rule (same thresholds as ``BeliefEngine``)."""
    name = "confidence-stop"

    def __init__(self, cfg: DecisionConfig = DecisionConfig()):
        self.cfg = cfg

    def __call__(self, view):
        d, _ = terminal_decision(view.belief, view.n_eff, self.cfg)
        return "confident" if d == Decision.ACCEPT else None


def terminal_decision(belief: np.ndarray, n_eff: float, cfg: DecisionConfig = DecisionConfig()) -> Tuple[Decision, int]:
    """ACCEPT the leading class iff p_top >= tau_accept, log-margin >= margin_min and n_eff >= n_eff_min; otherwise ABSTAIN.
    (Contradiction handling belongs to ``BeliefEngine``; this is the single-shot rule used for stopping/abstention in W5.)"""
    p = np.asarray(belief, float)
    order = np.argsort(-p, kind="stable")
    top = int(order[0])
    lm = float(np.log(max(p[top], 1e-12)) - np.log(max(p[order[1]], 1e-12))) if len(p) > 1 else float("inf")
    ok = p[top] >= cfg.tau_accept and lm >= cfg.margin_min and n_eff >= cfg.n_eff_min
    return (Decision.ACCEPT if ok else Decision.ABSTAIN), top
