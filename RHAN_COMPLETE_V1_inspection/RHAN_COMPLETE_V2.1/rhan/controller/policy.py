"""Bridge: run a W6 controller inside the W5 harness as a ``Policy`` (same budgets, same views, same terminal decision).

The controller only chooses which offered acquisition to make, or to stop.  It has no access to labels or the environment, and the final
accept/abstain decision is computed from the belief by the shared terminal rule, never by the controller."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from ..active_perception.policies import GreedyIGPolicy, Policy
from ..active_perception.types import Action, PolicyView
from ..belief.engine import DecisionConfig
from .build import build_controller_input
from .guarded import GuardedController


class ControllerPolicy(Policy):
    def __init__(self, controller: GuardedController, class_names: Sequence[str], ranker: Optional[GreedyIGPolicy] = None,
                 decision_cfg: DecisionConfig = DecisionConfig(), name: str = "controller",
                 decision_fn: Optional[Callable[[PolicyView], str]] = None):
        """``decision_fn(view) -> "ACCEPT" | "ABSTAIN"``: the authoritative rule's verdict on the current belief.  Default: the single-shot W5 rule."""
        self.controller, self.class_names, self.ranker, self.decision_cfg, self.name = controller, list(class_names), ranker, decision_cfg, name
        self.decision_fn = decision_fn
        self.history, self.inputs = [], []

    def start_episode(self, episode_key: str) -> None:
        super().start_episode(episode_key)
        self.controller.reset()
        if self.ranker is not None:
            self.ranker.start_episode(episode_key)
        self.history, self.inputs = [], []

    def act(self, view: PolicyView) -> Action:
        gains = None
        if self.ranker is not None and view.candidates:
            self.ranker.act(view)                                 # populates last_scores (gain per cost); its own choice is not used
            gains = self.ranker.last_scores
        inp = build_controller_input(view, self.class_names, gains, decision_cfg=self.decision_cfg,
                                     decision=None if self.decision_fn is None else self.decision_fn(view))
        d = self.controller.decide(inp)
        self.history.append(d)
        self.inputs.append(inp)
        p = d.proposal
        tag = f"{p.source}{' (fallback: ' + d.reason + ')' if d.fallback_used and d.reason else ''}"
        if p.kind == "observe":
            return Action.observe(int(p.target), tag)
        return Action.stop(f"{p.kind}: {tag}")
