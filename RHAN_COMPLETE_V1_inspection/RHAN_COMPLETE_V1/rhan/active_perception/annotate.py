"""Candidate annotation from the world model, using the ACQUIRED history only.

For every affordable candidate the annotator forms a W4 query window (history = the last H acquired observations in acquisition order,
query pose = the candidate's pose, next-acquisition time gap) and returns low-dimensional signals.  It receives the ``PolicyView`` and
nothing else, so it cannot read hidden features (a hidden-information test mutates them).

Signals: ``pred_vis`` (predicted visibility), ``pred_feat_std`` (mean predictive std of the forecast feature), ``pred_conf`` (the scoring
head's max-probability on the forecast MEAN feature — the exploitable quantity of ``ForecastConfidencePolicy``), ``pred_epi``
(ensemble disagreement, 0 for a single model).
"""
from __future__ import annotations

from typing import Callable, Dict, Mapping

import numpy as np

from ..world_model.data import Windows
from .types import PolicyView

Predictor = Callable[[Windows], Dict[str, np.ndarray]]


def as_predictor(obj) -> Predictor:
    if hasattr(obj, "members"):                      # WorldEnsemble
        return lambda w: obj.predict(w)
    def f(w: Windows):
        mean, std, vis, z = obj.predict_np(w)
        return {"mean": mean, "std": std, "vis": vis, "epistemic_std": np.zeros_like(std)}
    return f


def query_windows(view: PolicyView, history: int = 4, dt_scale: float = 10.0) -> Windows:
    n = len(view.hist_features)
    H = min(history, n)
    W = len(view.candidates)
    D = view.hist_features.shape[1]
    acq = np.arange(n)
    sel = slice(n - H, n)
    hx = np.zeros((W, H, D), np.float32); hp = np.zeros((W, H, 7), np.float32); hv = np.zeros((W, H), np.float32)
    hd = np.zeros((W, H), np.float32); hm = np.ones((W, H), bool); hf = np.zeros((W, H), np.int64)
    hx[:] = view.hist_features[sel]; hp[:] = view.hist_poses[sel]; hv[:] = view.hist_visibility[sel]
    hd[:] = (n - acq[sel]) / dt_scale; hf[:] = acq[sel]
    qpose = np.stack([c.pose for c in view.candidates]).astype(np.float32) if W else np.zeros((0, 7), np.float32)
    last_x = np.repeat(view.hist_features[-1][None], W, 0); last_pose = np.repeat(view.hist_poses[-1][None], W, 0)
    return Windows(hx, hp, hv, hd, hm, qpose, np.full(W, 1.0 / dt_scale, np.float32), last_x, last_pose,
                   np.zeros((W, D), np.float32), np.zeros(W, np.float32), np.array([view.episode_key] * W), hf,
                   np.full(W, n, np.int64), None)


class WorldModelAnnotator:
    def __init__(self, predictor, score_fn, history: int = 4, dt_scale: float = 10.0):
        self.predict = as_predictor(predictor)
        self.score_fn, self.history, self.dt_scale = score_fn, history, dt_scale

    def annotate(self, view: PolicyView) -> Mapping[int, Mapping[str, float]]:
        if not view.candidates:
            return {}
        w = query_windows(view, self.history, self.dt_scale)
        out = self.predict(w)
        logits = np.asarray(self.score_fn(out["mean"].astype(np.float32)))
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        epi = out.get("epistemic_std")
        return {c.cid: {"pred_vis": float(out["vis"][i]), "pred_feat_std": float(np.mean(out["std"][i])),
                        "pred_conf": float(p[i].max()), "pred_epi": float(np.mean(epi[i])) if epi is not None else 0.0}
                for i, c in enumerate(view.candidates)}
