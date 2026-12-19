"""WP06 latent-planning baseline: random-shooting MPC over predicted information gain.

This is an HONEST baseline for comparison with ``greedy_ig`` through the existing ``compare_policies`` on
identical episodes.  It is not tuned to win and no thresholds are asserted here.  It reads only ``PolicyView``
(never labels or unacquired features).  Every predictor call is counted and capped by ``max_predictor_calls``
per decision; the count is exposed on the policy (``predictor_calls`` total, ``last_act_predictor_calls``)
and stamped into the action note and ``EpisodeResult.predictor_calls``.

Honest limits (do NOT read this as a belief-updating planner):

* Later steps append the predicted mean feature/pose/visibility to the history of the ORIGINAL view and
  score each gain with the same original belief.  The belief is NOT updated with the predicted logits
  (the WP06 design proposed that), so predicted gains add up without diminishing returns.
* Surrogate observations copy the last history quality (or a fixed 0.75 when the history is empty); their
  quality is not re-estimated from the predicted observation.
* When the predictor-call budget is exhausted, shooting stops.  Every candidate sequence is scored on the
  prefix that was actually evaluated: both gain and cost come from that same prefix (no truncated gain
  divided by a full-sequence cost).
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from ..active_perception.annotate import query_windows
from ..active_perception.gain import GainEstimator
from ..active_perception.policies import Policy
from ..active_perception.types import Action, PolicyView
from ..core.config import BaseConfig
from ..core.errors import ConfigError
from ..core.seed import derive_seed


class LatentPlanningPolicy(Policy):
    name = "latent_planner"

    def __init__(self, predictor, obs, dependence, cfg, n_samples: int = 16, seed: int = 0,
                 horizon: int = 3, n_shoot: int = 64, cost_exponent: float = 1.0,
                 max_predictor_calls: int = 256, history: int = 4, dt_scale: float = 10.0):
        if int(horizon) < 1:
            raise ConfigError("horizon must be >= 1")
        if int(n_shoot) < 1:
            raise ConfigError("n_shoot must be >= 1")
        if int(max_predictor_calls) < 1:
            raise ConfigError("max_predictor_calls must be >= 1")
        if float(cost_exponent) <= 0:
            raise ConfigError("cost_exponent must be > 0")
        self.predictor, self.obs, self.dep, self.cfg = predictor, obs, dependence, cfg
        self.n_samples, self.seed = int(n_samples), int(seed)
        self.horizon, self.n_shoot, self.alpha = int(horizon), int(n_shoot), float(cost_exponent)
        self.max_predictor_calls = int(max_predictor_calls)
        self.history, self.dt_scale = int(history), float(dt_scale)
        self.predictor_calls = 0
        self.last_act_predictor_calls = 0
        self._calls_this_act = 0
        self.last_predicted_gains = {}

    def start_episode(self, episode_key: str) -> None:
        super().start_episode(episode_key)
        self.predictor_calls = 0
        self.last_act_predictor_calls = 0
        self.last_predicted_gains = {}

    def _predict(self, w):
        if self._calls_this_act >= self.max_predictor_calls:
            return None
        self._calls_this_act += 1
        self.predictor_calls += 1
        if hasattr(self.predictor, "predict_np"):
            mean, std, vis, _z = self.predictor.predict_np(w)
            return mean, std, vis
        out = self.predictor.predict(w)
        return out["mean"], out["std"], out["vis"]

    def _gain_est(self, view: PolicyView) -> GainEstimator:
        return GainEstimator(view, self.dep, self.cfg, self.obs, self.n_samples, self.seed)

    def _append_prediction(self, view: PolicyView, cand, mean: np.ndarray, vis: float) -> PolicyView:
        frame = int(view.hist_frames[-1]) + 1 if len(view.hist_frames) else int(cand.frame_id)
        return dataclasses.replace(
            view,
            hist_features=np.vstack([view.hist_features, mean[None].astype(np.float32)]),
            hist_poses=np.vstack([view.hist_poses, cand.pose[None].astype(np.float32)]),
            hist_visibility=np.append(view.hist_visibility, float(vis)),
            hist_quality=np.append(view.hist_quality, view.hist_quality[-1] if len(view.hist_quality) else 0.75),
            hist_frames=np.append(view.hist_frames, frame),
            hist_cids=tuple(view.hist_cids) + (int(cand.cid),),
        )

    def act(self, view: PolicyView) -> Action:
        if not view.candidates:
            return Action.stop("no affordable candidate")
        self._calls_this_act = 0
        cands = list(view.candidates)
        est = self._gain_est(view)

        # Baseline fallback: always affordable; lowest candidate index wins ties.
        fallback = cands[0]
        w_all = query_windows(view, self.history, self.dt_scale)
        pred = self._predict(w_all)
        if pred is None:
            self.last_act_predictor_calls = self._calls_this_act
            self.last_predicted_gains = {}
            return Action.observe(fallback.cid, f"latent_planner: call budget exhausted | predictor_calls={self._calls_this_act}")
        means, _stds, vis_arr = pred
        first_gain = {c.cid: float(est.gain(c, float(vis_arr[i]))) for i, c in enumerate(cands)}
        first_mean = {c.cid: np.asarray(means[i], np.float32) for i, c in enumerate(cands)}
        first_vis = {c.cid: float(vis_arr[i]) for i, c in enumerate(cands)}

        rng = np.random.default_rng(derive_seed("w6-latent-planner", self.seed, view.episode_key, view.step))
        best = None                                   # (score, first_index, seq_index, first_cid, total_gain, seq)
        budget_exhausted = False
        for shoot in range(self.n_shoot):
            if budget_exhausted:
                break
            perm = rng.permutation(len(cands))
            seq = []
            planned_cost = 0.0
            for j in perm:
                c = cands[int(j)]
                if c.cost <= 0 or planned_cost + float(c.cost) > float(view.remaining_cost) + 1e-12:
                    continue
                seq.append(c)
                planned_cost += float(c.cost)
                if len(seq) >= self.horizon:
                    break
            if not seq:
                continue
            evaluated = [seq[0]]                     # prefix actually scored (gain and cost agree)
            total_gain = first_gain[seq[0].cid]
            spent = float(seq[0].cost)
            prev_cand, prev_mean, prev_vis = seq[0], first_mean[seq[0].cid], first_vis[seq[0].cid]
            cur_view = view
            for c in seq[1:]:
                cur_view = self._append_prediction(cur_view, prev_cand, prev_mean, prev_vis)
                one = dataclasses.replace(cur_view, candidates=(c,))
                w1 = query_windows(one, self.history, self.dt_scale)
                out1 = self._predict(w1)
                if out1 is None:
                    budget_exhausted = True
                    break
                m1, _s1, v1 = out1
                g = float(est.gain(c, float(v1[0])))
                total_gain += g
                spent += float(c.cost)
                evaluated.append(c)
                prev_cand, prev_mean, prev_vis = c, np.asarray(m1[0], np.float32), float(v1[0])
            score = total_gain / (max(spent, 1e-9) ** self.alpha)
            first_idx = next(i for i, c in enumerate(cands) if c.cid == seq[0].cid)
            key = (-score, first_idx, shoot)
            if best is None or key < best[0]:
                best = (key, seq[0].cid, total_gain, spent, [c.cid for c in evaluated])
            if self._calls_this_act >= self.max_predictor_calls:
                budget_exhausted = True
        if best is None:
            chosen, score, gain, spent, seq_ids = fallback.cid, 0.0, 0.0, 0.0, []
        else:
            _, chosen, gain, spent, seq_ids = best
            score = gain / (max(spent, 1e-9) ** self.alpha)
        self.last_predicted_gains = first_gain
        self.last_act_predictor_calls = self._calls_this_act
        note = (f"latent_planner: gain={gain:.4f} score={score:.4f} seq={seq_ids} "
                f"predictor_calls={self._calls_this_act}")
        return Action.observe(int(chosen), note)
