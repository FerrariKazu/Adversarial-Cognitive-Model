"""Drive a ``Session`` against recorded views: an evaluator-side stand-in for the physical world.

``ReplayWorld`` holds the recorded views of ONE static object (the hidden pool and its label).  It reveals a view's content only when the system
acquires it, charges the acquisition, and enforces the budget.  It wraps the W5 ``OfflineReplayEnvironment``, so the free initial view, the cost
rule (base + move cost) and the budget are *the same code* the active-perception stage (S7) was evaluated with, and the environment's own
integrated belief is available to cross-check the belief the inference API computes from the very same acquisitions.

Nothing here is part of the deployed system: a real deployment replaces ``ReplayWorld`` by cameras.  What the system under test receives is only
what a camera would give it: the offered views' METADATA (id, camera, frame id, cost, pose) before acquisition, and the acquired view's content after.

``drive`` runs one episode with either the system's own planner (``mode="plan"``: controller proposal, validated, deterministic fallback) or a
``Policy`` from the active-perception package (the conventional acquisition baselines).  The belief and the decision always come from the Session.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from ..active_perception import Action, OfflineReplayEnvironment, Policy
from ..core.errors import ConfigError
from ..core.hashing import sha256_obj
from ..core.types import CameraView
from .pipeline import RHANSystem, Session, SessionDecision, ViewSpec


@dataclass(frozen=True)
class Revealed:
    """The content of one acquired view (what a camera returns)."""
    cid: int
    features: np.ndarray
    frame_id: int
    camera: Optional[CameraView]
    visibility: float
    quality: float
    cost: float


class ReplayWorld:
    def __init__(self, env: OfflineReplayEnvironment, seed: int, key: str):
        self._env = env
        self.key, self.seed = key, int(seed)
        self._env.reset(self.seed, key)
        self._revealed_initial = False

    # ------------------------------------------------------------------ what a system may ask
    @property
    def done(self) -> bool:
        return bool(self._env.done)

    @property
    def remaining_cost(self) -> float:
        return float(self._env.remaining_cost)

    @property
    def remaining_steps(self) -> int:
        return int(self._env.remaining_steps)

    @property
    def spent(self) -> float:
        return float(self._env.spent)

    @property
    def condition_hash(self) -> str:
        return self._env.condition_hash

    @property
    def initial_view_id(self) -> str:
        """Evidence id of the free initial view: arms that start from the same value start from the same observation."""
        return str(self._env.records[0].evidence_id)

    def offered(self) -> List[ViewSpec]:
        """Affordable, not-yet-acquired views as METADATA only (no features, no visibility, no label)."""
        v = self._env.view()
        return [ViewSpec(int(c.cid), c.camera, int(c.frame_id), float(c.cost), tuple(float(x) for x in c.pose)) for c in v.candidates]

    def initial(self) -> Revealed:
        """The free first view (identical for every system and policy that replays the same (seed, key))."""
        if self._revealed_initial:
            raise ConfigError("the initial view was already revealed")
        self._revealed_initial = True
        return self._reveal(0, 0.0)

    def acquire(self, cid: int) -> Revealed:
        before = self._env.spent
        self._env.step(Action.observe(int(cid), "replay-world"))
        return self._reveal(len(self._env.h_feat) - 1, float(self._env.spent - before))

    def _reveal(self, i: int, cost: float) -> Revealed:
        e = self._env
        return Revealed(int(e.h_cid[i]), np.asarray(e.h_feat[i], np.float32).copy(), int(e.h_frame[i]), e.records[i].meta.camera, float(e.h_vis[i]),
                        float(e.h_q[i]), float(cost))

    # ------------------------------------------------------------------ evaluator-only
    def truth(self) -> int:
        return int(self._env.evaluator_truth())

    def reference_belief(self) -> np.ndarray:
        """The W5 environment's own integrated belief over the same acquisitions (cross-check only)."""
        return np.asarray(self._env.integ.belief, np.float64)


@dataclass
class DriveResult:
    session: Session
    cids: List[int]                       # acquired candidate ids in order (the free initial view is not listed)
    spent: float
    stop_reason: str                      # "controller-stop: ..." | "policy-stop: ..." | "budget-exhausted"
    decision: SessionDecision             # terminal decision (no evidence can be requested any more)
    max_belief_diff_vs_w5: float          # max |Session belief - W5 environment belief| over every step of the episode
    label: int
    condition_hash: str
    initial_view_id: str

    @property
    def n_obs(self) -> int:
        return len(self.cids) + 1

    @property
    def belief(self) -> np.ndarray:
        return np.asarray(self.session.snapshot.belief, np.float64)

    def trace_digest(self) -> str:
        """A digest of everything an audit would compare between two runs: acquisitions, evidence ids, belief hashes and decisions."""
        s = self.session
        return sha256_obj({"cids": self.cids, "spent": round(self.spent, 9), "stop": self.stop_reason,
                           "evidence": [r.evidence_id for r in s.ledger.evidence_records()],
                           "snapshots": [(h.belief_hash, h.decision.value, h.ledger_head) for h in s.engine.history],
                           "decision": self.decision.to_dict(), "proposals": [(p["kind"], p["cid"], p["source"], p["fallback_used"]) for p in s.proposals]})[:20]


def drive(system: RHANSystem, world: ReplayWorld, mode: Union[str, Policy] = "plan", *, session_id: Optional[str] = None, finalize: bool = True,
          ledger_path: Optional[str | Path] = None) -> DriveResult:
    """One episode.  ``mode="plan"`` uses ``Session.plan``; a ``Policy`` object chooses among the offered views from the Session's ``PolicyView``.
    ``ledger_path`` persists the session's hash-chained evidence ledger (JSON lines) for later verification."""
    if not (isinstance(mode, str) and mode == "plan") and not isinstance(mode, Policy):
        raise ConfigError(f"mode must be 'plan' or a Policy, got {mode!r}")             # None, or any other string, must not silently mean "plan"
    s = system.session(session_id or world.key, ledger_path=ledger_path)
    pol: Optional[Policy] = None if isinstance(mode, str) else mode
    if pol is not None:
        pol.start_episode(world.key)
    diff = 0.0

    def check() -> float:
        return float(np.abs(np.asarray(s.snapshot.belief, np.float64) - world.reference_belief()).max())

    r0 = world.initial()
    s.observe(r0.features, frame_id=r0.frame_id, camera=r0.camera, visibility=r0.visibility, quality=r0.quality, cid=-1, cost=0.0,
              budget_remaining=len(world.offered()))
    diff = max(diff, check())
    cids: List[int] = []
    reason = "budget-exhausted"
    while not world.done:
        offered = world.offered()
        if not offered:
            break
        if pol is None:
            res = s.plan(offered, remaining_cost=world.remaining_cost, remaining_steps=world.remaining_steps)
            if res.kind != "observe":
                reason = f"controller-stop: {res.reason}"
                break
            cid = int(res.cid)                                              # type: ignore[arg-type]
        else:
            act = pol.act(s.policy_view(offered, world.remaining_cost, world.remaining_steps))
            if act.kind != "observe":
                reason = f"policy-stop: {act.note}"
                break
            cid = int(act.cid)                                              # type: ignore[arg-type]
        r = world.acquire(cid)
        cids.append(cid)
        s.observe(r.features, frame_id=r.frame_id, camera=r.camera, visibility=r.visibility, quality=r.quality, cid=cid, cost=r.cost,
                  budget_remaining=len(world.offered()))
        diff = max(diff, check())
    dec = s.finalize() if finalize else s.decide()
    return DriveResult(s, cids, world.spent, reason, dec, diff, world.truth(), world.condition_hash, world.initial_view_id)

