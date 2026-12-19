"""W5 data types: what a policy may see (``PolicyView``), what it may do (``Action``), and what an episode records.

A policy NEVER receives the environment, the label, or the features / visibility of a view it has not acquired.  It receives:
the integrated belief over the acquired evidence, the acquired history, and per-candidate METADATA (pose, camera, cost, novelty and
optional model signals computed from the acquired history only).  ``tests/synthetic/test_w5_active_perception.py`` mutates the hidden
data and asserts the view is unchanged.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core.hashing import sha256_obj
from ..core.types import CameraView, EvidenceRecord


@dataclass(frozen=True, eq=False)
class CandidateInfo:
    cid: int                                  # opaque id (index into the environment's candidate list)
    pose: np.ndarray                          # (7,) camera_pose_features of the candidate view
    camera: Optional[CameraView]
    frame_id: int                             # recorded frame id (replay) / next frame id (controlled)
    cost: float                               # acquisition cost (> 0), a public rule of the environment
    novelty: float                            # min distance between this pose and the acquired poses
    signals: Mapping[str, float] = field(default_factory=dict)   # model signals (world model) computed from acquired history only


@dataclass(frozen=True, eq=False)
class PolicyView:
    episode_key: str
    step: int                                 # number of acquisitions made after the initial view
    n_classes: int
    label_space_id: str
    provenance: str                           # "OBSERVED" | "SIMULATED"
    belief: np.ndarray                        # (C,) integrated belief over acquired evidence (UNVALIDATED)
    n_eff: float
    entropy: float
    records: Tuple[EvidenceRecord, ...]
    hist_features: np.ndarray                 # (n,D) acquired features
    hist_poses: np.ndarray                    # (n,7)
    hist_visibility: np.ndarray               # (n,) assessed after acquisition
    hist_quality: np.ndarray                  # (n,)
    hist_frames: np.ndarray                   # (n,) recorded frame ids
    hist_cids: Tuple[int, ...]                # candidate ids acquired (-1 for the initial view)
    remaining_cost: float
    remaining_steps: int
    candidates: Tuple[CandidateInfo, ...]     # AFFORDABLE, not-yet-acquired candidates only

    def with_signals(self, signals: Mapping[int, Mapping[str, float]]) -> "PolicyView":
        cands = tuple(dataclasses.replace(c, signals=dict(signals.get(c.cid, {}))) if c.cid in signals else c for c in self.candidates)
        return dataclasses.replace(self, candidates=cands)

    def content_hash(self) -> str:
        """Hash of everything a policy can see — used by the hidden-information tests."""
        return sha256_obj({"k": self.episode_key, "step": self.step, "belief": self.belief.round(12).tolist(),
                           "rec": [r.evidence_id for r in self.records], "hf": self.hist_features.round(9).tolist(),
                           "hp": self.hist_poses.round(9).tolist(), "hv": self.hist_visibility.round(9).tolist(),
                           "cands": [(c.cid, c.pose.round(9).tolist(), c.frame_id, round(c.cost, 9), round(c.novelty, 9),
                                      sorted((k, round(float(v), 9)) for k, v in c.signals.items())) for c in self.candidates],
                           "rc": round(self.remaining_cost, 9), "rs": self.remaining_steps})


@dataclass(frozen=True)
class Action:
    kind: str                                 # "observe" | "stop"
    cid: Optional[int] = None
    note: str = ""

    @staticmethod
    def observe(cid: int, note: str = "") -> "Action":
        return Action("observe", int(cid), note)

    @staticmethod
    def stop(note: str = "") -> "Action":
        return Action("stop", None, note)


@dataclass(frozen=True)
class Budget:
    """Cost budget for ADDITIONAL acquisitions (the initial view is given for free and identical for every policy)."""
    max_cost: float
    max_steps: int = 10 ** 9


@dataclass
class StepRecord:
    step: int
    cid: int
    cost: float
    spent: float
    belief: List[float]
    entropy: float
    n_eff: float
    note: str = ""


@dataclass
class EpisodeResult:
    policy: str
    episode_key: str
    condition_hash: str
    label: int
    belief: np.ndarray
    belief_trace: List[np.ndarray]
    steps: List[StepRecord]
    n_acq: int
    spent: float
    top_class: int
    correct: bool
    nll: float
    entropy: float
    decision: str
    stop_reason: str
    trace_hash: str
    provenance: str
    acq_visibility: float = float("nan")      # mean assessed visibility of the ACQUIRED views (excluding the initial one)
    n_eff: float = float("nan")               # effective number of independent observations behind ``belief`` (input of the terminal rule)
    predictor_calls: int = 0                  # total predictor calls made by the policy in this episode (0 for non-model policies)

    def summary(self) -> Dict[str, Any]:
        return {"policy": self.policy, "episode": self.episode_key, "n_acq": self.n_acq, "spent": round(self.spent, 6),
                "correct": self.correct, "nll": round(self.nll, 6), "entropy": round(self.entropy, 6), "decision": self.decision,
                "stop_reason": self.stop_reason}
