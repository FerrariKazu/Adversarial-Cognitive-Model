"""W5 view-selection policies.  All consume the same ``PolicyView``; none sees labels or unacquired features.

random           uniform over affordable candidates (seeded per episode)
fixed_script     a pre-specified candidate order, independent of beliefs and signals
fixed_sweep      farthest-pose-first coverage sweep (belief-independent)
max_uncertainty  candidate with the largest world-model predictive std of its forecast feature (query-by-uncertainty)
forecast_conf    candidate whose FORECAST feature the head is most confident about (exploitable by forecast error; kept as a foil)
greedy_ig        expected entropy reduction per cost under the class-conditional observation model (no world model)
world_model      greedy_ig with the candidate's visibility from the world model, shrunk by a CALIB/online ``TrustGate``

Each action carries a short note with the top candidate scores (audit trail).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..core.seed import derive_seed
from ..evidence import DependenceModel, IntegratorConfig
from .gain import GainEstimator
from .obsmodel import ClassConditionalObsModel
from .trust import TrustGate
from .types import Action, CandidateInfo, PolicyView


class Policy:
    name = "policy"

    def start_episode(self, episode_key: str) -> None:
        self.episode_key = episode_key

    def act(self, view: PolicyView) -> Action:
        raise NotImplementedError

    @staticmethod
    def _argmax(view: PolicyView, scores: Sequence[float], label: str) -> Action:
        s = np.asarray(scores, float)
        i = int(np.argmax(s))                                   # lowest candidate index wins ties (candidates are in cid order)
        top = np.argsort(-s, kind="stable")[:3]
        note = label + ": " + ", ".join(f"{view.candidates[j].cid}={s[j]:.4f}" for j in top)
        return Action.observe(view.candidates[i].cid, note)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def start_episode(self, episode_key):
        super().start_episode(episode_key)
        self.rng = np.random.default_rng(derive_seed("w5-random-policy", self.seed, episode_key))

    def act(self, view):
        if not view.candidates:
            return Action.stop("no affordable candidate")
        return Action.observe(view.candidates[int(self.rng.integers(len(view.candidates)))].cid, "random")


class FixedScriptPolicy(Policy):
    """Follow a pre-specified candidate order regardless of beliefs and signals.

    ``reusable=False`` (replay: a view can be acquired once) -> the first still-available id in script order;
    ``reusable=True`` (controlled: a move can be repeated) -> ``script[step % len]``, falling back to the next affordable entry."""
    name = "fixed_script"

    def __init__(self, script: Optional[Sequence[int]] = None, reusable: bool = False):
        self.script, self.reusable = (list(script) if script is not None else None), reusable

    def act(self, view):
        if not view.candidates:
            return Action.stop("no affordable candidate")
        avail = {c.cid for c in view.candidates}
        order = self.script if self.script is not None else sorted(avail)
        start = (view.step % len(order)) if self.reusable else 0
        for cid in order[start:] + order[:start]:
            if cid in avail:
                return Action.observe(cid, "script")
        return Action.observe(min(avail), "script-fallback")


class FixedSweepPolicy(Policy):
    name = "fixed_sweep"

    def act(self, view):
        if not view.candidates:
            return Action.stop("no affordable candidate")
        return self._argmax(view, [c.novelty for c in view.candidates], "novelty")


class _SignalPolicy(Policy):
    key = ""

    def act(self, view):
        if not view.candidates:
            return Action.stop("no affordable candidate")
        if any(self.key not in c.signals for c in view.candidates):
            raise ValueError(f"{self.name} needs the '{self.key}' signal: run the episode with a WorldModelAnnotator")
        return self._argmax(view, [c.signals[self.key] for c in view.candidates], self.key)


class MaxUncertaintyPolicy(_SignalPolicy):
    name, key = "max_uncertainty", "pred_feat_std"


class ForecastConfidencePolicy(_SignalPolicy):
    name, key = "forecast_conf", "pred_conf"


class GreedyIGPolicy(Policy):
    name = "greedy_ig"

    def __init__(self, obs: ClassConditionalObsModel, dependence: Optional[DependenceModel] = None,
                 cfg: Optional[IntegratorConfig] = None, n_samples: int = 32, seed: int = 0, cost_exponent: float = 1.0,
                 min_gain: Optional[float] = None):
        self.obs, self.dep, self.cfg = obs, dependence or DependenceModel(), cfg or IntegratorConfig()
        self.n_samples, self.seed, self.alpha, self.min_gain = n_samples, seed, cost_exponent, min_gain
        self.last_scores: Dict[int, float] = {}

    def _vis(self, cand: CandidateInfo, view: PolicyView) -> Optional[float]:
        return None

    def act(self, view):
        if not view.candidates:
            return Action.stop("no affordable candidate")
        est = GainEstimator(view, self.dep, self.cfg, self.obs, self.n_samples, self.seed)
        gains = np.array([est.gain(c, self._vis(c, view)) for c in view.candidates])
        scores = gains / np.array([c.cost for c in view.candidates]) ** self.alpha
        self.last_scores = {c.cid: float(s) for c, s in zip(view.candidates, scores)}
        if self.min_gain is not None and gains.max() < self.min_gain:
            return Action.stop(f"max expected gain {gains.max():.4f} < {self.min_gain}")
        return self._argmax(view, scores, "gain/cost")


class WorldModelPolicy(GreedyIGPolicy):
    name = "world_model"

    def __init__(self, *a, trust: Optional[TrustGate] = None, use_gate: bool = True, vis_key: str = "pred_vis", **kw):
        super().__init__(*a, **kw)
        self.trust, self.use_gate, self.vis_key = trust or TrustGate(0.0), use_gate, vis_key
        self._pending = None

    def start_episode(self, episode_key):
        super().start_episode(episode_key)
        self.trust.reset()
        self._pending = None

    def _tau(self) -> float:
        return self.trust.tau() if self.use_gate else 1.0

    def _vis(self, cand, view):
        pv = cand.signals.get(self.vis_key)
        if pv is None:
            return None
        tau = self._tau()
        if tau <= 1e-9:
            return None                               # exactly the model-free policy
        marg = float(np.mean(view.hist_visibility))
        return tau * float(pv) + (1.0 - tau) * marg

    def act(self, view):
        if self._pending is not None and len(view.hist_visibility) > self._pending[0]:     # score the previous prediction
            self.trust.update(self._pending[1], float(view.hist_visibility[-1]), self._pending[2])
            self._pending = None
        a = super().act(view)
        if a.kind == "observe":
            c = next(c for c in view.candidates if c.cid == a.cid)
            if self.vis_key in c.signals:
                self._pending = (len(view.hist_visibility), float(c.signals[self.vis_key]), float(np.mean(view.hist_visibility)))
            a = Action(a.kind, a.cid, a.note + f" | tau={self._tau():.2f}")
        return a
