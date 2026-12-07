"""W5 environments: offline replay of recorded multi-view sets, and a controlled camera simulator.

Both expose the same interface and hand policies only a ``PolicyView``.  They differ in what a "candidate" is:

* ``OfflineReplayEnvironment`` — the candidates are the other recorded frames of ONE static object; "acquiring" a frame reveals its
  recorded features.  Limits (documented, tested): only views that were recorded can be chosen; the world does not react to the
  choice; valid for static objects only.  Provenance of evidence: OBSERVED.
* ``ControlledCameraEnvironment`` — the candidates are camera moves in a simulator (``ControlledViewWorld`` or any ``SimulatorInterface``
  with the same camera kinematics); an acquisition executes the move and generates a NEW observation.  Provenance: SIMULATED.

Equal conditions across policies (tested): same object/seed, same initial view (given free), same candidate set and costs, same
budget, same scoring head, same integrator.  Common random numbers: the simulator's noise stream is indexed by acquisition number, so
two policies at the same step draw the same noise.  The environment holds the label privately; only ``evaluator_truth`` (called by
the evaluation harness) returns it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import BudgetExceeded
from ..core.hashing import sha256_bytes, sha256_obj
from ..core.provenance import Provenance
from ..core.seed import derive_seed
from ..core.types import (CameraView, EvidenceRecord, ObservationMeta, QualityAssessment, ScoreSet, Uncertainty)
from ..datasets.synthetic import _look_at_camera
from ..evidence import DependenceModel, IntegratorConfig, integrate_set
from ..evidence.integrator import SetIntegration
from ..ledger import EvidenceLedger
from ..objects.encoder import camera_pose_features
from ..reliability.metrics import entropy
from .types import Action, Budget, CandidateInfo, PolicyView

ScoreFn = Callable[[np.ndarray], np.ndarray]       # features (N,D) -> logits (N,C)


@dataclass
class ViewPool:
    """The recorded views of one static object (replay)."""
    features: np.ndarray
    poses: np.ndarray
    cameras: Sequence[CameraView]
    visibility: np.ndarray
    quality: np.ndarray
    frame_ids: np.ndarray
    label: int
    sequence_id: str


class _BaseEnv:
    PROVENANCE: Provenance = Provenance.OBSERVED

    def __init__(self, score_fn: ScoreFn, label_space_id: str, n_classes: int, budget: Budget,
                 dependence: Optional[DependenceModel] = None, integ_cfg: Optional[IntegratorConfig] = None,
                 model_id: str = "w5-head", source_id: str = "w5"):
        self.score_fn, self.label_space_id, self.C, self.budget = score_fn, label_space_id, n_classes, budget
        self.dependence = dependence or DependenceModel()
        base = integ_cfg or IntegratorConfig()
        import dataclasses as _dc
        self.integ_cfg = _dc.replace(base, allowed_provenance=(self.PROVENANCE.value,))
        self.model_id, self.source_id = model_id, source_id
        self._started = False

    # ----------------------------------------------------------- subclass hooks
    def _initial(self, seed: int):
        raise NotImplementedError

    def _candidates(self) -> List[Tuple[int, np.ndarray, Optional[CameraView], int, float]]:
        """(cid, pose, camera, frame_id, cost) of every acquirable candidate right now."""
        raise NotImplementedError

    def _acquire(self, cid: int):
        """-> (feature, pose, camera, visibility, quality, frame_id, realised_cost)"""
        raise NotImplementedError

    def _label(self) -> int:
        raise NotImplementedError

    def _static_signature(self) -> Dict:
        raise NotImplementedError

    # ----------------------------------------------------------- core
    def reset(self, seed: int, key: Optional[str] = None) -> PolicyView:
        self.seed = int(seed)
        self.key = key or f"{type(self).__name__}-{seed}"
        self.object_id = f"{self.key}/obj"
        self.ledger = EvidenceLedger(ledger_id=f"w5-{self.key}", allowed=(self.PROVENANCE,))
        self.records: List[EvidenceRecord] = []
        self.h_feat: List[np.ndarray] = []
        self.h_pose: List[np.ndarray] = []
        self.h_vis: List[float] = []
        self.h_q: List[float] = []
        self.h_frame: List[int] = []
        self.h_cid: List[int] = []
        self.spent, self.steps, self.done, self.stop_reason = 0.0, 0, False, ""
        self.trace: List[Dict] = []
        feat, pose, cam, vis, q, frame = self._initial(seed)
        self._append(feat, pose, cam, vis, q, frame, -1)
        self._integrate()
        self._started = True
        self._cond = sha256_obj({"static": self._static_signature(), "key": self.key, "seed": self.seed,
                                 "budget": [self.budget.max_cost, self.budget.max_steps], "init": self.records[0].evidence_id,
                                 "cands": [(c[0], np.round(c[1], 6).tolist(), c[3], round(c[4], 6)) for c in self._candidates()]})[:20]
        self._update_done()
        return self.view()

    @property
    def condition_hash(self) -> str:
        return self._cond

    def _append(self, feat, pose, cam, vis, q, frame, cid) -> None:
        logits = np.asarray(self.score_fn(np.asarray(feat, np.float32)[None])[0], np.float64)
        digest = sha256_bytes(np.asarray(feat, np.float32).tobytes() + f"|{self.key}|{frame}".encode())
        meta = ObservationMeta(self.source_id, self.key, int(frame), digest, "feature_bytes", float(frame), cam, None,
                               {"mask_source": "NONE"})
        sc = ScoreSet(logits, self.label_space_id, self.model_id)
        rec = EvidenceRecord(meta, sc, Uncertainty.from_probs(sc.normalized()),
                             QualityAssessment(quality=float(np.clip(q, 0.0, 1.0)), visibility=float(vis), method="env-reported"), None,
                             self.object_id, self.PROVENANCE, "w5 acquisition", "w5-encoder")
        self.records.append(self.ledger.append_evidence(rec))
        self.h_feat.append(np.asarray(feat, np.float32)); self.h_pose.append(np.asarray(pose, np.float32))
        self.h_vis.append(float(vis)); self.h_q.append(float(q)); self.h_frame.append(int(frame)); self.h_cid.append(int(cid))

    def _integrate(self) -> None:
        """Integrate the acquired evidence with the SAME dependence model, covariates included, that the evidence stage (S4) used to fit it.

        The feature-similarity covariate needs a mean-centring vector that only a FITTED dependence model carries; with the unfitted heuristic
        model the raw cosine between two views of the same class is dominated by the shared class component, so features are withheld (cos_feat
        stays 'missing').  The planners' what-if integration (``GainEstimator``) cannot use it for a candidate (its features are hidden), so a
        planner is blind to feature redundancy that the realised belief does account for - a documented limitation, not a leak."""
        feats = None
        if self.dependence.feature_mean is not None:
            feats = {r.evidence_id: f for r, f in zip(self.records, self.h_feat)}
        self.integ: SetIntegration = integrate_set(self.records, self.dependence, self.integ_cfg, n_classes=self.C, features=feats)

    @property
    def remaining_cost(self) -> float:
        return float(self.budget.max_cost - self.spent)

    @property
    def remaining_steps(self) -> int:
        return int(self.budget.max_steps - self.steps)

    def _affordable(self) -> List[Tuple[int, np.ndarray, Optional[CameraView], int, float]]:
        if self.remaining_steps <= 0:
            return []
        return [c for c in self._candidates() if c[4] <= self.remaining_cost + 1e-9]

    def _update_done(self) -> None:
        if not self.done and not self._affordable():
            self.done, self.stop_reason = True, "budget-exhausted"

    def view(self) -> PolicyView:
        P = np.stack(self.h_pose)
        cands = []
        for cid, pose, cam, frame, cost in ([] if self.done else self._affordable()):
            cands.append(CandidateInfo(cid, np.asarray(pose, np.float32), cam, int(frame), float(cost),
                                       float(np.linalg.norm(P - pose[None], axis=1).min())))
        b = self.integ.belief
        return PolicyView(self.key, self.steps, self.C, self.label_space_id, self.PROVENANCE.value, b.copy(), float(self.integ.n_eff),
                          float(entropy(b[None])[0]), tuple(self.records), np.stack(self.h_feat), P, np.array(self.h_vis, np.float32),
                          np.array(self.h_q, np.float32), np.array(self.h_frame, np.int64), tuple(self.h_cid), self.remaining_cost,
                          self.remaining_steps, tuple(cands))

    def step(self, action: Action) -> PolicyView:
        if not self._started:
            raise RuntimeError("call reset() first")
        if self.done:
            raise RuntimeError("episode is over")
        if action.kind == "stop":
            self.done, self.stop_reason = True, "policy-stop"
            return self.view()
        if action.kind != "observe" or action.cid is None:
            raise ValueError(f"bad action {action}")
        cands = {c[0]: c for c in self._candidates()}
        if action.cid not in cands:
            raise ValueError(f"candidate {action.cid} is unknown or already acquired")
        cost = cands[action.cid][4]
        if cost > self.remaining_cost + 1e-9 or self.remaining_steps <= 0:
            raise BudgetExceeded(f"candidate {action.cid} costs {cost:.3f}; remaining budget {self.remaining_cost:.3f}")
        feat, pose, cam, vis, q, frame, real_cost = self._acquire(action.cid)
        if abs(real_cost - cost) > 1e-6:
            raise RuntimeError(f"environment cost model mismatch: announced {cost}, charged {real_cost}")
        self.spent += real_cost
        self.steps += 1
        self._append(feat, pose, cam, vis, q, frame, action.cid)
        self._integrate()
        self.trace.append({"step": self.steps, "cid": int(action.cid), "cost": float(real_cost), "spent": float(self.spent),
                           "belief": self.integ.belief.tolist(), "entropy": float(entropy(self.integ.belief[None])[0]),
                           "n_eff": float(self.integ.n_eff), "note": action.note})
        self._update_done()
        return self.view()

    # ----------------------------------------------------------- evaluator-only
    def evaluator_truth(self) -> int:
        """Ground-truth label. Called by the evaluation harness only; never passed to a policy."""
        return self._label()

    def verify(self) -> bool:
        return self.ledger.verify().ok


class OfflineReplayEnvironment(_BaseEnv):
    PROVENANCE = Provenance.OBSERVED

    def __init__(self, pool: ViewPool, *args, base_cost: float = 1.0, move_cost: float = 0.5, **kw):
        super().__init__(*args, **kw)
        self.__pool = pool                                   # private: label and hidden views live here
        self.base_cost, self.move_cost = base_cost, move_cost

    def _static_signature(self):
        p = self.__pool
        return {"kind": "replay", "seq": p.sequence_id, "n": len(p.features), "base": self.base_cost, "move": self.move_cost,
                "poses": sha256_bytes(np.asarray(p.poses, np.float32).tobytes())[:12]}

    def _initial(self, seed):
        p = self.__pool
        self._acquired = set()
        i = int(np.random.default_rng(derive_seed("w5-replay-start", seed, p.sequence_id)).integers(len(p.features)))
        self._acquired.add(i)
        self._cur = i
        return p.features[i], p.poses[i], p.cameras[i], p.visibility[i], p.quality[i], int(p.frame_ids[i])

    def _candidates(self):
        p = self.__pool
        cur = p.poses[self._cur]
        return [(j, p.poses[j], p.cameras[j], int(p.frame_ids[j]), self.base_cost + self.move_cost * float(np.linalg.norm(p.poses[j] - cur)))
                for j in range(len(p.features)) if j not in self._acquired]

    def _acquire(self, cid):
        p = self.__pool
        cost = self.base_cost + self.move_cost * float(np.linalg.norm(p.poses[cid] - p.poses[self._cur]))
        self._acquired.add(cid)
        self._cur = cid
        return p.features[cid], p.poses[cid], p.cameras[cid], p.visibility[cid], p.quality[cid], int(p.frame_ids[cid]), cost

    def _label(self):
        return int(self.__pool.label)


class ControlledCameraEnvironment(_BaseEnv):
    PROVENANCE = Provenance.SIMULATED

    def __init__(self, world, actions: Sequence[Sequence[float]], *args, **kw):
        super().__init__(*args, **kw)
        self.__world = world                                  # private: the hidden object state lives in the simulator
        self.actions = [np.clip(np.asarray(a, float), world.action_spec.low, world.action_spec.high) for a in actions]

    def _static_signature(self):
        w = self.__world
        return {"kind": "controlled", "C": w.C, "D": w.D, "actions": [a.round(6).tolist() for a in self.actions],
                "mu": sha256_bytes(np.asarray(w.mu, np.float32).tobytes())[:12], "base": w.base_cost, "move": w.move_cost}

    def _initial(self, seed):
        w = self.__world
        o = w.reset(seed)
        return o.feature, o.pose, w.camera(), o.visibility, o.quality, o.frame_id

    def _after(self, a: np.ndarray) -> Tuple[float, float]:
        w = self.__world
        return float((w.az + a[0]) % (2 * np.pi)), float(np.clip(w.el + a[1], 0.05, 1.2))

    def _candidates(self):
        w = self.__world
        out = []
        for k, a in enumerate(self.actions):
            az, el = self._after(a)
            cam = _look_at_camera(az, el)
            out.append((k, camera_pose_features(cam), cam, int(w.frame + 1), float(w.base_cost + w.move_cost * np.abs(a).sum())))
        return out

    def _acquire(self, cid):
        w = self.__world
        o = w.step(self.actions[cid])
        return o.feature, o.pose, w.camera(), o.visibility, o.quality, o.frame_id, float(o.cost)

    def _label(self):
        return int(self.__world.truth()["label"])


def pool_from_dataset(dat: Dict[str, np.ndarray], seq: str) -> ViewPool:
    """One recorded sequence of ``collect_action_dataset`` output as a replay pool (features/poses/cameras/visibility/quality)."""
    rows = np.where(dat["seq_ids"] == seq)[0]
    rows = rows[np.argsort(dat["frame_ids"][rows])]
    cams = [_look_at_camera(float(dat["az"][r]), float(dat["el"][r])) for r in rows]
    return ViewPool(dat["features"][rows], dat["poses"][rows], cams, dat["visibility"][rows], dat["quality"][rows], dat["frame_ids"][rows],
                    int(dat["labels"][rows[0]]), str(seq))
