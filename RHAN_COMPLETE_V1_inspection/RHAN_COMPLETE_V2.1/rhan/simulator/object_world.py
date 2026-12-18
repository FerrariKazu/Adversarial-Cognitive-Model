"""Controlled-camera object world: the smallest simulator that supports W4-Action, W5 (controlled mode) and tests.

A single hidden object (class c, instance offset, background nuisance) is observed through a camera on a sphere. ``step`` moves the
camera (action = d_azimuth, d_elevation); the observation is a feature vector generated like the synthetic fixture:
(0.4+0.6*vis)*(mu[c]+delta) + W@[cos az, sin az, el, 1] + nuisance + noise/sqrt(quality).  Visibility has a self-occlusion pattern
(some azimuths show less of the object) so that WHERE to look matters for evidence.  Everything produced is provenance SIMULATED and
no claim transfers to real images.  ``truth()`` is for evaluators only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from ..core.seed import derive_seed
from ..core.types import CameraView
from ..datasets.synthetic import _look_at_camera
from ..objects.encoder import camera_pose_features
from ..world_model.action import ActionSpec, SimObservation, SimulatorInterface


class ControlledViewWorld(SimulatorInterface):
    action_spec = ActionSpec(("d_azimuth", "d_elevation"), (-1.0, -0.4), (1.0, 0.4), additive=True)

    def __init__(self, n_classes: int = 6, dim: int = 24, class_sep: float = 1.6, inst_sigma: float = 0.6, bg_scale: float = 0.6,
                 noise_sigma: float = 0.8, view_scale: float = 0.5, cls_obj_weight: float = 0.45, world_seed: int = 0,
                 move_cost: float = 0.5, base_cost: float = 1.0, vis_floor: float = 0.4, vis_gain: float = 0.6):
        rng = np.random.default_rng(derive_seed("object-world-static", world_seed))
        self.C, self.D = n_classes, dim
        mu = rng.normal(0, 1, (n_classes, dim))
        self.mu = mu / np.linalg.norm(mu, axis=1, keepdims=True) * class_sep * math.sqrt(dim) / 2
        self.W = rng.normal(0, 1, (dim, 4)) * view_scale
        self.inst_sigma, self.bg_scale, self.noise_sigma, self.w_obj = inst_sigma, bg_scale, noise_sigma, cls_obj_weight
        self.bg_tex_mean = rng.normal(0, 1, dim) * bg_scale / 2 / 8
        self.move_cost, self.base_cost = move_cost, base_cost
        self.vis_floor, self.vis_gain = vis_floor, vis_gain            # object signal scales as vis_floor + vis_gain * visibility
        self._rng: Optional[np.random.Generator] = None
        self._hidden: Dict[str, Any] = {}
        self.frame = -1

    # ---------------------------------------------------------------- dynamics
    def _visibility(self, az: float, el: float) -> float:
        face = 0.6 + 0.4 * math.cos(az - self._hidden["face_az"])           # best seen from the 'face' azimuth
        return float(np.clip(face * (1.0 - 0.3 * abs(el - 0.4)), 0.15, 1.0))

    def _observe(self, az: float, el: float, cost: float) -> SimObservation:
        h, rng = self._hidden, self._rng
        vis = self._visibility(az, el)
        q = float(rng.uniform(0.5, 1.0))
        sig = (self.vis_floor + self.vis_gain * vis) * (self.mu[h["label"]] + h["delta"]) + self.W @ np.array([math.cos(az), math.sin(az), el, 1.0])
        e = 0.7 * h["e_prev"] + math.sqrt(1 - 0.49) * rng.normal(0, 1, self.D)
        h["e_prev"] = e
        feat = self.w_obj * sig + (1 - self.w_obj) * (h["bg_off"] + self.bg_tex_mean) + e * self.noise_sigma / math.sqrt(q) * 0.5
        self.frame += 1
        cam = _look_at_camera(az, el)
        return SimObservation(self.frame, feat.astype(np.float32), camera_pose_features(cam), vis, q, cost)

    def reset(self, seed: int, label: Optional[int] = None, az0: Optional[float] = None) -> SimObservation:
        self._rng = np.random.default_rng(derive_seed("object-world-episode", seed))
        r = self._rng
        self._hidden = {"label": int(r.integers(self.C)) if label is None else int(label), "delta": r.normal(0, self.inst_sigma, self.D),
                        "bg_off": r.normal(0, self.bg_scale, self.D), "face_az": float(r.uniform(0, 2 * np.pi)), "e_prev": r.normal(0, 1, self.D)}   # stationary AR(1) start: the first frame is not easier
        self.az = float(r.uniform(0, 2 * np.pi)) if az0 is None else float(az0)
        self.el = float(r.uniform(0.15, 0.7))
        self.frame = -1
        self.steps = 0
        return self._observe(self.az, self.el, self.base_cost)

    def step(self, action: np.ndarray) -> SimObservation:
        a = np.clip(np.asarray(action, float), [-1.0, -0.4], [1.0, 0.4])
        self.az = float((self.az + a[0]) % (2 * np.pi))
        self.el = float(np.clip(self.el + a[1], 0.05, 1.2))
        self.steps += 1
        return self._observe(self.az, self.el, self.base_cost + self.move_cost * float(np.abs(a).sum()))

    def camera(self) -> CameraView:
        """The agent's own current camera (known to the agent; not hidden state)."""
        return _look_at_camera(self.az, self.el)

    def truth(self) -> Dict[str, Any]:
        return {"label": self._hidden["label"], "face_az": self._hidden["face_az"]}

    def clone_rng_state(self):
        return self._rng.bit_generator.state


def collect_action_dataset(world: ControlledViewWorld, n_episodes: int, length: int, policy: str = "random", seed: int = 0):
    """Roll out episodes and return arrays aligned for ``make_windows(actions=...)``.

    actions[r] = the action executed BEFORE observation r (zeros for the first frame of an episode).
    policy: 'random' (independent uniform actions) | 'confounded' (action is a deterministic function of the current pose — used to
    demonstrate that the identifiability audit rejects such data)."""
    rng = np.random.default_rng(derive_seed("collect-actions", seed))
    F, P, V, S, FR, A, PREV, L, AZ, EL, Q = [], [], [], [], [], [], [], [], [], [], []
    spec = world.action_spec
    for ep in range(n_episodes):
        obs = world.reset(seed * 100003 + ep)
        lab = world.truth()["label"]
        prev_pose = obs.pose
        F.append(obs.feature); P.append(obs.pose); V.append(obs.visibility); S.append(f"ep{ep}"); FR.append(obs.frame_id)
        A.append(np.zeros(spec.dim)); PREV.append(obs.pose); L.append(lab); AZ.append(world.az); EL.append(world.el); Q.append(obs.quality)
        for t in range(1, length):
            if policy == "random":
                a = rng.uniform(spec.low, spec.high)
            elif policy == "confounded":
                a = np.array([0.8 * math.sin(2 * world.az), 0.3 * math.cos(3 * world.az)])
            else:
                raise ValueError(policy)
            prev_pose = obs.pose
            obs = world.step(a)
            F.append(obs.feature); P.append(obs.pose); V.append(obs.visibility); S.append(f"ep{ep}"); FR.append(obs.frame_id)
            A.append(np.clip(a, spec.low, spec.high)); PREV.append(prev_pose); L.append(lab); AZ.append(world.az); EL.append(world.el); Q.append(obs.quality)
    return {"features": np.array(F, np.float32), "poses": np.array(P, np.float32), "visibility": np.array(V, np.float32),
            "seq_ids": np.array(S), "frame_ids": np.array(FR), "actions": np.array(A, np.float32), "prev_state": np.array(PREV, np.float32),
            "labels": np.array(L), "az": np.array(AZ), "el": np.array(EL), "quality": np.array(Q, np.float32)}
