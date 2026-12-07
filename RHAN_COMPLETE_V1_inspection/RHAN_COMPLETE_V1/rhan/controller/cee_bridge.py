"""W6 <-> W7 bridge: let the guarded reasoning controller PROPOSE which offered experiment to run next.

Authority is unchanged from W6: the controller sees an immutable summary, may only choose among experiments the planner offered
(informative and affordable), and its choice is re-checked by the engine.  It cannot touch the posterior, cannot add hypotheses, cannot
approve a real-system experiment, and cannot decide that the claim is 'identified' (the engine's conclusion rule does, from the posterior,
a Bayes-factor condition and a goodness-of-fit test).  If it proposes ``stop`` early the run simply ends 'unresolved'.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from ..causal.engine import CEEEngine, PlanEntry
from ..causal.experiments import Experiment
from .guarded import GuardedController
from .types import (BeliefSummary, BudgetSummary, ControllerInput, EvidenceSummary, ExperimentSummary, HypothesisSummary, MAX_NAME, clean_text)

_BIG = 1e12


def cee_controller_input(engine: CEEEngine, entries: Sequence[PlanEntry], episode: str = "cee", top_k: int = 3) -> ControllerInput:
    post = engine.posterior_dict()
    ranked = sorted(post.items(), key=lambda kv: (-kv[1], kv[0]))
    p = np.array([v for _, v in ranked]) if ranked else np.array([1.0])
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    n_eff = float(1.0 / (p ** 2).sum())
    decision = "ACCEPT" if engine.conclude(record=False).kind == "identified" else "ABSTAIN"
    cost_left, steps_left = engine.remaining()
    provs = sorted({o.provenance.value for o in engine.outcomes}) or ["NONE"]
    offered = [e for e in entries if e.affordable and e.informative]
    exps = tuple(ExperimentSummary(clean_text(e.experiment.eid, MAX_NAME), float(e.cost), float(e.eig),
                                   f"{e.experiment.regime}, n={e.experiment.n}, separates {len(e.separates)} pair(s)") for e in offered)
    hyps = tuple(HypothesisSummary(clean_text(s.hid, MAX_NAME), float(post.get(s.hid, 0.0)), clean_text(s.description, 120)) for s in engine.scms)
    # EvidenceSummary was designed for perception: quality / visibility / pose gap do not apply to experiments and are reported as 0.0.
    return ControllerInput(
        clean_text(episode, MAX_NAME),
        BeliefSummary(tuple((clean_text(h, MAX_NAME), float(v)) for h, v in ranked[:top_k]), entropy, n_eff, decision),
        EvidenceSummary(len(engine.outcomes), "/".join(provs), 0.0, 0.0, 0.0),
        BudgetSummary(float(min(cost_left, _BIG)), int(min(steps_left, 10 ** 9)), len(engine.outcomes)),
        (), exps, hyps, ("stop", "run_experiment") if exps else ("stop",))


def guarded_chooser(guarded: GuardedController, episode: str = "cee") -> Callable[[CEEEngine, List[PlanEntry]], Optional[Experiment]]:
    """Engine chooser driven by a ``GuardedController`` (primary model + validator + deterministic fallback)."""
    def choose(engine: CEEEngine, entries: List[PlanEntry]) -> Optional[Experiment]:
        d = guarded.decide(cee_controller_input(engine, entries, episode))
        if d.proposal.kind != "run_experiment":
            return None
        for e in entries:
            if e.experiment.eid == d.proposal.target:
                return e.experiment
        return None
    return choose
