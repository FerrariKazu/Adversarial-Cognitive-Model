"""Build the typed ``ControllerInput`` from a W5 ``PolicyView`` (summaries only: no tensors, no labels, no ledger handle)."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from ..active_perception.stopping import terminal_decision
from ..active_perception.types import PolicyView
from ..belief.engine import DecisionConfig
from .types import (BeliefSummary, BudgetSummary, CandidateSummary, ControllerInput, EvidenceSummary, ExperimentSummary,
                    HypothesisSummary, MAX_NAME, clean_text)


PRECISION = 6                                                      # decimals: the same rounding ``ControllerInput.to_dict`` applies


def _q(x: float) -> float:
    """Quantise to the precision of the serialised input.  The typed input and the text a model reads then carry IDENTICAL information (a fixed
    point of ``to_dict``), and a choice cannot flip on numerical noise below that precision (e.g. Monte-Carlo gains of symmetric candidates)."""
    return round(float(x), PRECISION)


def build_controller_input(view: PolicyView, class_names: Sequence[str], gains: Optional[Mapping[int, float]] = None,
                           experiments: Sequence[ExperimentSummary] = (), hypotheses: Sequence[HypothesisSummary] = (),
                           decision_cfg: DecisionConfig = DecisionConfig(), top_k: int = 3, decision: Optional[str] = None) -> ControllerInput:
    """``decision`` ("ACCEPT" | "ABSTAIN") is what the caller's authoritative rule says NOW.  When it is not given, the single-shot W5 rule
    (``terminal_decision``) is used, which knows nothing about contradictions or revision hysteresis; a caller that runs the W3 belief engine
    (the inference API) passes the engine's own verdict so that the controller can never stop while the engine still asks for evidence."""
    order = np.argsort(-view.belief, kind="stable")[:top_k]
    if decision is None:
        decision = terminal_decision(view.belief, view.n_eff, decision_cfg)[0].value
    elif decision not in ("ACCEPT", "ABSTAIN"):
        raise ValueError(f"decision must be 'ACCEPT' or 'ABSTAIN', got {decision!r}")
    P = view.hist_poses
    gap = 0.0
    if len(P) > 1:
        d = np.linalg.norm(P[:, None] - P[None], axis=-1)
        gap = _q(d[np.triu_indices(len(P), 1)].min())
    cands = tuple(CandidateSummary(c.cid, _q(c.cost), _q(c.novelty), None if gains is None or c.cid not in gains else _q(gains[c.cid]),
                                   tuple(sorted((k, _q(v)) for k, v in c.signals.items()))) for c in view.candidates)
    caps = ("observe", "stop") + (("run_experiment",) if experiments else ())
    return ControllerInput(
        view.episode_key,
        BeliefSummary(tuple((clean_text(class_names[int(i)], MAX_NAME), _q(view.belief[i])) for i in order), _q(view.entropy), _q(view.n_eff), decision),
        EvidenceSummary(len(view.records), view.provenance, _q(np.mean(view.hist_quality)), _q(np.mean(view.hist_visibility)), gap),
        BudgetSummary(_q(view.remaining_cost), int(view.remaining_steps), int(view.step)),
        cands, tuple(experiments), tuple(hypotheses), caps)
