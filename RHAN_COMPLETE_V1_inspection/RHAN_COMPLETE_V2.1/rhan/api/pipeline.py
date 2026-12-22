"""``RHANSystem`` and ``Session``: the integrated inference-time API over a finished run directory.

    system = RHANSystem.from_run("runs/r1")            # loads head, reliability models, dependence model, decision rule, world model
    s = system.session("object-17")                    # one object / one decision problem = one provenance-bound ledger
    s.observe(x, frame_id=0, camera=cam, visibility=0.9, quality=0.8)       # x = the vector the semantic head consumes
    s.decide()                                         # ACCEPT / RETAIN / REVISE / REQUEST_EVIDENCE / ABSTAIN with reasons
    s.trace()                                          # JSON audit trace: evidence ids, belief hashes, ledger head, proposals, forecasts
    s.forecast(cameras, frame_ids)                     # world-model forecast signals: PREDICTED, never evidence
    s.plan(candidates, remaining_cost=3.0)             # next-view proposal: INFERRED, validated, deterministic fallback, never evidence

Authority boundaries (each one is exercised by a test or by stage S9, not only documented):
  * only OBSERVED, provenance-bound records reach the ledger, and only through ``RecordFactory`` (the same code stage S4 evaluates);
  * a forecast is PREDICTED and a proposal is INFERRED: neither is ever appended to the ledger or moves the belief;
  * the accept / abstain decision is computed from the belief by the W3 rule alone; the controller can only choose which offered view to take;
  * nothing here is "calibrated" or "validated": the reliability status travels with the record and stays UNVALIDATED without a certificate.

What this class does NOT do: turn an image into the head's input vector.  That is the frozen encoder plus the object representation (stages S0/S2
on the machine that holds the weights); ``observe`` takes the resulting vector.  ``Perceiver`` is the (optional) adapter protocol for that step.
"""
from __future__ import annotations

import dataclasses

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

from ..active_perception import (Action, CandidateInfo, ClassConditionalObsModel, GreedyIGPolicy, PolicyView, TrustGate, WorldModelAnnotator,
                                 WorldModelPolicy)
from ..belief.contradiction import ContradictionConfig
from ..belief.engine import BeliefEngine, BeliefSnapshot, DecisionConfig
from ..controller import ControllerPolicy, GuardedController
from ..core.errors import ConfigError, DependencyUnavailable
from ..core.hashing import sha256_obj
from ..core.provenance import Decision, MaskSource, Provenance
from ..core.types import CameraView, ClassSpace
from ..evidence import DependenceModel, IntegratorConfig
from ..ledger.ledger import EvidenceLedger
from ..objects.encoder import camera_pose_features
from ..orchestration.common import stage_config_of
from ..orchestration.context import to_jsonable
from ..orchestration.reader import RunReader
from ..orchestration.stage_perception import load_head
from ..perception.heads import HeadConfig, SemanticHead
from ..reliability.calibrators import calibrator_from_dict
from ..reliability.certificate import ReliabilityRegistry
from ..reliability.ensemble import DeepEnsemble
from ..reliability.error_predictor import ErrorPredictor, descriptor_matrix
from ..reliability.metrics import entropy as _entropy_rows
from ..reliability.shift import ShiftDetector
from ..world_model import ModelSet
from .records import RecordFactory

TRACE_FORMAT = "rhan-trace/1"
BIG = 10 ** 9


# ------------------------------------------------------------------------------------------------------------------ public value types
@dataclass(frozen=True)
class ViewSpec:
    """A view the system may ask for: metadata only, never content.  ``cost`` is the caller's public acquisition cost (> 0)."""
    cid: int
    camera: Optional[CameraView]
    frame_id: int
    cost: float
    pose: Optional[Tuple[float, ...]] = None

    def pose_vector(self) -> np.ndarray:
        if self.pose is not None:
            p = np.asarray(self.pose, np.float32).reshape(-1)
            if p.shape[0] != 7 or not np.isfinite(p).all():
                raise ConfigError(f"the pose of view {self.cid} must be 7 finite numbers, got {p.shape[0]} values")
            return p
        return camera_pose_features(self.camera).astype(np.float32) if self.camera is not None else np.zeros(7, np.float32)


class Perceiver(Protocol):
    """Adapter from raw input to the head's input vector (frozen encoder + object representation).  Implement it where the weights live."""

    def __call__(self, image: Any) -> Dict[str, Any]:
        """Return {'features': (D,), 'visibility': float, 'quality': float, optional 'box': 4 floats, optional 'image_id': str}."""


@dataclass(frozen=True)
class SessionDecision:
    decision: Decision
    accepted_class: Optional[str]
    top_class: str
    p_top: float
    n_eff: float
    log_margin: float
    reasons: Tuple[str, ...]
    reliability: str
    evidence_ids: Tuple[str, ...]
    ledger_head: str
    belief_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {"decision": self.decision.value, "accepted_class": self.accepted_class, "top_class": self.top_class, "p_top": self.p_top, "n_eff": self.n_eff,
                "log_margin": self.log_margin, "reasons": list(self.reasons), "reliability": self.reliability, "evidence_ids": list(self.evidence_ids),
                "ledger_head": self.ledger_head, "belief_hash": self.belief_hash}


@dataclass(frozen=True)
class Forecast:
    provenance: Provenance
    signals: Dict[int, Dict[str, float]]            # per query: pred_vis, pred_feat_std, pred_conf, pred_epi
    note: str = "world-model forecast of unobserved views; never evidence"

    def to_dict(self) -> Dict[str, Any]:
        return {"provenance": self.provenance.value, "signals": {str(k): v for k, v in self.signals.items()}, "note": self.note}


@dataclass(frozen=True)
class PlanResult:
    kind: str                                        # "observe" | "stop" | "none"
    cid: Optional[int]
    provenance: Provenance                           # always INFERRED
    source: str                                      # controller that produced it ("deterministic", or the primary's name)
    fallback_used: bool                              # the deterministic controller decided: no primary, or its proposal was missing / rejected / the circuit was open (see ``note``)
    reason: str                                      # the proposal's rationale
    input_hash: str
    note: str = ""                                   # why the fallback was used ("" = the primary proposal was accepted, "no-primary" = deterministic only)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "cid": self.cid, "provenance": self.provenance.value, "source": self.source, "fallback_used": self.fallback_used,
                "reason": self.reason, "input_hash": self.input_hash, "note": self.note}


# ------------------------------------------------------------------------------------------------------------------ reliability models
@dataclass
class ReliabilityModels:
    """The per-observation reliability descriptors of stage S3, recomputed for a new observation.  They describe; they never move the belief."""
    calibrator: Any
    ensemble: DeepEnsemble
    shift: ShiftDetector
    error: Optional[ErrorPredictor]

    @staticmethod
    def from_run(rd: RunReader, head0: SemanticHead) -> "ReliabilityModels":
        d = rd.upstream_dir("S3")
        calibrator = calibrator_from_dict(json.loads((d / "calibrator.json").read_text(encoding="utf-8")))
        meta = json.loads((d / "ensemble.json").read_text(encoding="utf-8"))
        hc = HeadConfig.from_dict(meta["head_config"])
        members = [head0]
        for i in range(1, int(meta["n_members"])):
            m = SemanticHead(hc)
            m.load_state_dict(torch.load(d / f"ens_member_{i}.pt", map_location="cpu", weights_only=True))
            members.append(m.eval())
        ep = json.loads((d / "error_predictor.json").read_text(encoding="utf-8"))
        return ReliabilityModels(calibrator, DeepEnsemble(members), ShiftDetector.load(d), None if ep.get("status") == "SKIPPED" else ErrorPredictor.from_dict(ep))

    def describe(self, x: np.ndarray, logits: np.ndarray, quality: float, visibility: float) -> Dict[str, Optional[float]]:
        """Descriptors of ONE observation (x: (1,D), logits: (1,C))."""
        epi = self.ensemble.predict(x)["epistemic"]
        ood = self.shift.score(x)
        pc = None
        if self.error is not None:
            D = descriptor_matrix(self.calibrator.apply(logits), epi, ood, np.array([quality]), np.array([visibility]))
            pc = float(self.error.predict(D)[0])
        return {"epistemic": float(epi[0]), "ood_score": float(ood[0]), "p_correct": pc}


# ------------------------------------------------------------------------------------------------------------------ the system
class RHANSystem:
    def __init__(self, *, classes: ClassSpace, which: str, head: SemanticHead, factory: RecordFactory, reliability: ReliabilityModels,
                 dependence: DependenceModel, icfg: IntegratorConfig, dcfg: DecisionConfig, world: Optional[ModelSet], world_history: int,
                 obs: Optional[ClassConditionalObsModel], acquisition: Dict[str, Any], controller_factory: Callable[[], GuardedController],
                 planner: str, fingerprint: Dict[str, Any], limitations: List[str], seed: int):
        self.classes, self.which, self.head, self.factory, self.reliability = classes, which, head, factory, reliability
        self.dependence, self.icfg, self.dcfg = dependence, icfg, dcfg
        self.world, self.world_history, self.obs, self.acquisition = world, world_history, obs, acquisition
        self.controller_factory, self.planner, self.fingerprint_, self.limitations, self.seed = controller_factory, planner, fingerprint, list(limitations), seed
        self.annotator = None if world is None else WorldModelAnnotator(world, self.head_logits, history=world_history)
        self.input_dim = int(head.cfg.in_dim) if hasattr(head.cfg, "in_dim") else None
        self.open_set = None            # optional rhan.reliability.openset.OpenSetDetector (D-060); None = V1 behaviour, decisions bit-identical

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_run(cls, run_dir: str | Path, *, controller_factory: Optional[Callable[[], GuardedController]] = None, planner: str = "greedy_ig",
                 seed: Optional[int] = None, use_refinement: bool = False) -> "RHANSystem":
        """Load a finished run.  Needs S0, S3, S4 and the head stage S4 read (S1 or S2); S5 (forecasts) and S7 (planning) are optional.

        ``planner`` is the information-gain ranker behind ``plan``: "greedy_ig" (model-free; the default, because no gate result supports the
        world-model ranker) or "world_model" (visibility forecast shrunk by the CALIB trust prior, needs S5 and S7)."""
        if planner not in ("greedy_ig", "world_model"):
            raise ConfigError("planner must be 'greedy_ig' or 'world_model'")
        if use_refinement:
            from ..refinement.control import control_root_for, parent_identity
            from ..refinement.registry import Registry
            cr = control_root_for(run_dir)
            reg = Registry(cr)
            active = reg.active_child(parent_identity(run_dir))
            if active is not None:
                raise ConfigError("refinement child %s exists but loading a refined run is not supported in this version (refit not implemented)" % active)
        rd = RunReader(run_dir)
        s4 = rd.stage_config("S4") if rd.is_done("S4") else None
        if s4 is None:
            rd.require("S4")
        which = s4["logits_from"]                                           # type: ignore[index]
        rd.require("S0", "S3", "S4", which)
        classes, meta = rd.data_meta()
        head = load_head(rd, which, "head" if which == "S1" else "head_obj")
        d4 = rd.read_json("S4", "decision_config.json")
        dependence = DependenceModel.load(rd.upstream_dir("S4") / "dependence.json")
        icfg = IntegratorConfig(beta=float(d4["integrator_gain"]), beta_status="FITTED")
        dcfg = DecisionConfig.from_dict(d4["decision_config"])
        model_id = f"rhan-{which}-head:{rd.layout.digest_of(which)}"
        calibrator = calibrator_from_dict(rd.read_json("S3", "calibrator.json"))
        registry = ReliabilityRegistry(None, accept_development=False)       # no certificate is loaded here: nothing is ever VALIDATED
        factory = RecordFactory(classes, model_id, meta["encoder_id"] or "unknown", calibrator, registry,
                                MaskSource.PREDICTED if which == "S2" else MaskSource.NONE, meta["source"],
                                "file_bytes" if meta["source"] == "feature-store" else "synthetic_id")
        limits: List[str] = ["every belief and threshold is UNVALIDATED until the corresponding gate has a final-test report",
                             "the input to observe() is the head's input vector; computing it from pixels needs the frozen encoder (not part of this class)"]
        reliab = ReliabilityModels.from_run(rd, head)
        world, hist = None, 0
        head_space = "S2" if which == "S2" else "S0"
        if rd.is_done("S5"):
            s5 = rd.stage_config("S5")
            ok = s5["feature_from"] == head_space and (which == "S2" or stage_config_of(rd, "S1")["feature"] == "cls")
            if ok:
                world, hist = ModelSet.load(rd.upstream_dir("S5") / "world"), int(s5["history"])
            else:
                limits.append(f"the world model (S5) was trained on {s5['feature_from']} features, not the head's input space: forecasts are disabled")
        else:
            limits.append("S5 is not DONE: no forecasts")
        obs, acq = None, {}
        if rd.is_done("S7"):
            acq = rd.read_json("S7", "acquisition.json")
            if acq["feature_space"] == which:
                obs = ClassConditionalObsModel.load(rd.upstream_dir("S7") / "obs_model.npz")
            else:
                limits.append("S7 used a different feature space than the head input: planning is disabled")
        else:
            limits.append("S7 is not DONE: no observation model, so plan() is unavailable")
        if planner == "world_model" and (world is None or obs is None):
            raise DependencyUnavailable("planner='world_model' needs S5 (forecasts) and S7 (observation model, trust prior) to be DONE")
        run = json.loads(rd.layout.run_json.read_text(encoding="utf-8")) if rd.layout.run_json.exists() else {}
        fp = {"run_name": run.get("name"), "run_config_hash": run.get("config_hash"), "classes": classes.space_id, "model_id": model_id,
              "stages": {s: rd.layout.digest_of(s) for s in ("S0", which, "S3", "S4", "S5", "S7") if rd.layout.digest_of(s)},
              "decision_config_hash": sha256_obj(dcfg.to_dict())[:16], "dependence_status": dependence.status, "planner": planner}
        return cls(classes=classes, which=which, head=head, factory=factory, reliability=reliab, dependence=dependence, icfg=icfg, dcfg=dcfg, world=world,
                   world_history=hist, obs=obs, acquisition=acq, controller_factory=controller_factory or (lambda: GuardedController(None)), planner=planner,
                   fingerprint=fp, limitations=limits, seed=int(run.get("seed", 0) if seed is None else seed))

    # ------------------------------------------------------------------ helpers
    def attach_open_set(self, detector: Any) -> "RHANSystem":
        """Attach an open-set detector (an ``OpenSetDetector`` or the directory S10 saved it in, ``<run>/S10_open_set/detector``).  From then on every ``Session`` records a
        per-view verdict and ``decide()`` turns a standing conclusion into ABSTAIN when the part looks unfamiliar.  ``None`` detaches it (V1 behaviour)."""
        if detector is not None and not hasattr(detector, "verdicts"):
            from ..reliability.openset import OpenSetDetector
            detector = OpenSetDetector.load(detector)
        self.open_set = detector
        return self

    def head_logits(self, x: np.ndarray) -> np.ndarray:
        return self.head.logits_np(np.asarray(x, np.float32))

    def make_ranker(self) -> Optional[GreedyIGPolicy]:
        if self.obs is None:
            return None
        n = int(self.acquisition.get("n_samples", 12))
        if self.planner == "world_model":
            return WorldModelPolicy(self.obs, self.dependence, self.icfg, n, self.seed, trust=TrustGate(float(self.acquisition.get("trust_prior", 0.0))))
        return GreedyIGPolicy(self.obs, self.dependence, self.icfg, n, self.seed)

    def session(self, session_id: str, *, ledger_path: Optional[str | Path] = None) -> "Session":
        return Session(self, session_id, ledger_path=ledger_path)

    def describe(self) -> Dict[str, Any]:
        """What this system is, as strict JSON (tuples become lists, non-finite numbers become null)."""
        return to_jsonable({"fingerprint": self.fingerprint_, "classes": list(self.classes.names), "head_input": self.which, "head_input_dim": self.input_dim,
                            "planner": self.planner, "forecasts": self.world is not None, "planning": self.obs is not None,
                            "decision_config": self.dcfg.to_dict(), "limitations": list(self.limitations)})


# ------------------------------------------------------------------------------------------------------------------ one decision problem
@dataclass
class _Acquired:
    features: np.ndarray
    pose: np.ndarray
    visibility: float
    quality: float
    frame_id: int
    cid: int


class Session:
    def __init__(self, system: RHANSystem, session_id: str, *, ledger_path: Optional[str | Path] = None):
        self.system, self.id = system, session_id
        self.ledger = EvidenceLedger(ledger_path, ledger_id=f"rhan-session:{session_id}")
        self._feat: Dict[str, np.ndarray] = {}
        self.engine = BeliefEngine(self.ledger, system.classes, system.dependence, system.icfg, ContradictionConfig(), system.dcfg,
                                   feature_provider=lambda r: self._feat.get(r.meta.image_sha256))
        self._acq: List[_Acquired] = []
        self.snapshot: Optional[BeliefSnapshot] = None
        self.spent = 0.0
        self.proposals: List[Dict[str, Any]] = []           # INFERRED audit
        self.forecasts: List[Dict[str, Any]] = []           # PREDICTED audit
        self._policy: Optional[ControllerPolicy] = None
        self.open_set_audit: List[Dict[str, Any]] = []      # INFERRED audit of per-view open-set verdicts (never evidence, never in the ledger)
        self.step_log: List[Dict[str, Any]] = []            # what the replay recorder needs per acquisition (camera geometry, cost, running spend); audit only
        self.candidate_log: List[Dict[str, Any]] = []       # the candidates offered at each plan() call and the proposal made (INFERRED audit only)

    # ------------------------------------------------------------------ evidence
    def observe(self, features: np.ndarray, *, frame_id: int, camera: Optional[CameraView] = None, image_id: Optional[str] = None, visibility: float = 1.0,
                quality: float = 1.0, box: Optional[Sequence[float]] = None, cid: int = -1, cost: float = 0.0, image_bytes: Optional[bytes] = None,
                budget_remaining: int = 0) -> BeliefSnapshot:
        """Add ONE observed view.  ``features`` is the vector the semantic head consumes; the belief is revised and the decision re-derived."""
        x = np.asarray(features, np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise ConfigError("features contain NaN/inf")
        if self.system.input_dim is not None and x.shape[0] != self.system.input_dim:
            raise ConfigError(f"expected a feature vector of length {self.system.input_dim}, got {x.shape[0]}")
        if not (np.isfinite(visibility) and np.isfinite(quality)):
            raise ConfigError("visibility and quality must be finite numbers (they are clipped to [0, 1])")
        if not (np.isfinite(cost) and cost >= 0.0):
            raise ConfigError(f"the acquisition cost must be a finite number >= 0, got {cost}")
        if box is not None and (len(box) != 4 or not np.isfinite(np.asarray(box, np.float64)).all()):
            raise ConfigError("a box is four finite numbers (x0, y0, x1, y1)")
        vis, q = float(np.clip(visibility, 0.0, 1.0)), float(np.clip(quality, 0.0, 1.0))
        logits = self.system.head_logits(x[None])
        desc = self.system.reliability.describe(x[None], logits, q, vis)
        iid = image_id or f"{self.id}/{int(frame_id)}"
        rec = self.system.factory.make(logits[0], self.id, int(frame_id), iid, camera=camera, visibility=vis, quality=q, box=box, **desc).canonical()
        self._feat[rec.meta.image_sha256] = x
        self.snapshot = self.engine.add_evidence(rec, image_bytes=image_bytes, budget_remaining=int(budget_remaining))
        if self.system.open_set is not None:
            v = self.system.open_set.verdicts(x[None], logits)[0]
            self.open_set_audit.append({"frame_id": int(frame_id), "state": v.state, "score": v.score, "fired": list(v.fired)})
        pose = camera_pose_features(camera).astype(np.float32) if camera is not None else np.zeros(7, np.float32)
        self._acq.append(_Acquired(x, pose, vis, q, int(frame_id), int(cid)))
        self.spent += float(cost)
        self.step_log.append({"k": len(self._acq) - 1, "frame_id": int(frame_id), "cid": int(cid), "cost": float(cost), "spent": float(self.spent), "visibility": vis, "quality": q,
                              "camera": None if camera is None else {"center": [float(v) for v in camera.center()], "axis": [float(v) for v in camera.axis()]},
                              "snapshot_index": int(self.snapshot.index)})
        return self.snapshot

    def observe_image(self, image: Any, perceiver: Perceiver, *, frame_id: int, camera: Optional[CameraView] = None, **kw: Any) -> BeliefSnapshot:
        """``perceiver`` turns the raw input into the head's input vector (frozen encoder + object representation)."""
        out = perceiver(image)
        if not isinstance(out, Mapping) or "features" not in out:
            raise ConfigError("a Perceiver returns a mapping with at least 'features' (the head's input vector); got " + type(out).__name__)
        return self.observe(out["features"], frame_id=frame_id, camera=camera, image_id=out.get("image_id"), visibility=out.get("visibility", 1.0),
                            quality=out.get("quality", 1.0), box=out.get("box"), **kw)

    @property
    def n_observations(self) -> int:
        return len(self._acq)

    # ------------------------------------------------------------------ belief and decision
    def _need_evidence(self) -> BeliefSnapshot:
        if self.snapshot is None:
            raise ConfigError("no evidence yet: call observe() first")
        return self.snapshot

    def belief(self) -> Dict[str, float]:
        s = self._need_evidence()
        return {n: float(p) for n, p in zip(self.system.classes.names, s.belief)}

    def decide(self) -> SessionDecision:
        s = self._need_evidence()
        names = self.system.classes.names
        d = SessionDecision(s.decision, None if s.accepted_class is None else names[s.accepted_class], names[s.top_class], float(s.p_top), float(s.n_eff),
                            float(s.log_margin), tuple(s.decision_reasons), s.reliability.value, tuple(s.evidence_ids), s.ledger_head, s.belief_hash)
        return self._apply_open_set(d)

    def open_set_unfamiliar(self) -> bool:
        """Sequence-level open-set verdict: True when at least ``seq_fraction`` of the views so far were flagged UNFAMILIAR (False when no detector is attached)."""
        det = self.system.open_set
        if det is None or not self.open_set_audit:
            return False
        return (sum(a["state"] == "UNFAMILIAR" for a in self.open_set_audit) / len(self.open_set_audit)) >= det.seq_fraction

    def _apply_open_set(self, d: SessionDecision) -> SessionDecision:
        """A conclusion that stands (ACCEPT/RETAIN/REVISE) becomes ABSTAIN with reason ``unfamiliar_part`` when the open-set check says the part is not a known one.
        Decisions that already withhold (REQUEST_EVIDENCE, ABSTAIN) are left as they are; the belief, ledger and evidence ids are untouched."""
        if not self.open_set_unfamiliar() or d.decision not in (Decision.ACCEPT, Decision.RETAIN, Decision.REVISE):
            return d
        n = sum(a["state"] == "UNFAMILIAR" for a in self.open_set_audit)
        return dataclasses.replace(d, decision=Decision.ABSTAIN, accepted_class=None,
                                   reasons=d.reasons + (f"unfamiliar_part: {n} of {len(self.open_set_audit)} views flagged by the open-set check",))

    def _engine_verdict(self) -> str:
        """What the W3 belief engine says NOW, in the two-valued form the controller's stop rule needs: a conclusion currently stands (ACCEPT,
        RETAIN, REVISE) or it does not (REQUEST_EVIDENCE, ABSTAIN).  The controller therefore cannot stop while the engine still asks for
        evidence, e.g. because of an unresolved contradiction that the single-shot W5 rule does not see."""
        s = self._need_evidence()
        return "ACCEPT" if s.decision in (Decision.ACCEPT, Decision.RETAIN, Decision.REVISE) else "ABSTAIN"

    def finalize(self) -> SessionDecision:
        """The episode is over (stopped, or nothing affordable remains): no further evidence can be requested.  Re-derives the decision with
        ``budget_remaining=0`` (a pending REQUEST_EVIDENCE becomes ABSTAIN) and records it as a new snapshot.  The ledger gains one integration
        note and no evidence; the belief is unchanged."""
        s = self._need_evidence()
        if s.decision != Decision.REQUEST_EVIDENCE:
            return self.decide()
        self.snapshot = self.engine.revise(budget_remaining=0)
        return self.decide()

    # ------------------------------------------------------------------ views for planning and forecasting
    def policy_view(self, candidates: Sequence[ViewSpec], remaining_cost: float, remaining_steps: int = BIG) -> PolicyView:
        s = self._need_evidence()
        P = np.stack([a.pose for a in self._acq])
        taken = {a.cid for a in self._acq if a.cid >= 0}
        cands = []
        for c in candidates:
            if c.cid in taken or c.cost <= 0 or c.cost > remaining_cost + 1e-9 or remaining_steps <= 0:
                continue
            pose = c.pose_vector()
            cands.append(CandidateInfo(int(c.cid), pose, c.camera, int(c.frame_id), float(c.cost), float(np.linalg.norm(P - pose[None], axis=1).min())))
        b = np.asarray(s.belief, np.float64)
        return PolicyView(self.id, len(self._acq) - 1, self.system.classes.n, self.system.classes.space_id, Provenance.OBSERVED.value, b.copy(), float(s.n_eff),
                          float(_entropy_rows(b[None])[0]), tuple(self.ledger.evidence_records()), np.stack([a.features for a in self._acq]), P,
                          np.array([a.visibility for a in self._acq], np.float32), np.array([a.quality for a in self._acq], np.float32),
                          np.array([a.frame_id for a in self._acq], np.int64), tuple(a.cid for a in self._acq), float(remaining_cost), int(remaining_steps),
                          tuple(cands))

    def forecast(self, cameras: Sequence[CameraView], frame_ids: Sequence[int]) -> Forecast:
        """World-model signals for hypothetical views.  PREDICTED: recorded in the trace, never appended to the ledger, never moves the belief."""
        if self.system.annotator is None:
            raise DependencyUnavailable("no world model is loaded (stage S5 not DONE, or trained on another feature space)")
        if len(cameras) != len(frame_ids):
            raise ConfigError("forecast needs one frame id per camera")
        # query ids live far above any acquisition id so that a forecast can never be mistaken for (or filtered as) an acquired candidate
        specs = [ViewSpec(BIG + i, c, int(f), 1.0) for i, (c, f) in enumerate(zip(cameras, frame_ids))]
        view = self.policy_view(specs, remaining_cost=float("inf"))
        sig = {int(k) - BIG: {m: float(v) for m, v in d.items()} for k, d in self.system.annotator.annotate(view).items()}
        out = Forecast(Provenance.PREDICTED, sig)
        self.forecasts.append({"step": view.step, "frames": [int(f) for f in frame_ids], **out.to_dict()})
        return out

    def plan(self, candidates: Sequence[ViewSpec], *, remaining_cost: float, remaining_steps: int = BIG) -> PlanResult:
        """Which offered view to acquire next (or stop).  The proposal is INFERRED: validated against the offered candidates, replaced by the
        deterministic controller's proposal on any failure, and never written to the ledger.  The decision is not the controller's."""
        if self.system.obs is None:
            raise DependencyUnavailable("planning needs stage S7 (TRAIN-fitted observation model); it is not DONE for this run")
        view = self.policy_view(candidates, remaining_cost, remaining_steps)
        if self._policy is None:
            self._policy = ControllerPolicy(self.system.controller_factory(), self.system.classes.names, ranker=self.system.make_ranker(),
                                            decision_cfg=self.system.dcfg, name="session", decision_fn=lambda _view: self._engine_verdict())
            self._policy.start_episode(self.id)
        if not view.candidates:
            res = PlanResult("stop", None, Provenance.INFERRED, "session", False, "no affordable candidate", view.content_hash()[:16])
        else:
            if self.system.annotator is not None:
                view = view.with_signals(self.system.annotator.annotate(view))
            act: Action = self._policy.act(view)
            d = self._policy.history[-1]
            res = PlanResult(act.kind, act.cid, Provenance.INFERRED, d.proposal.source, bool(d.fallback_used), d.proposal.rationale,
                             self._policy.inputs[-1].content_hash(), d.reason)
        self.proposals.append({"step": view.step, **res.to_dict()})
        self.candidate_log.append({"step": view.step, "proposed": res.to_dict().get("cid"), "kind": res.kind,
                                   "candidates": [{"cid": int(c.cid), "cost": float(c.cost), "frame_id": int(c.frame_id),
                                                   "center": None if c.camera is None else [float(v) for v in c.camera.center()],
                                                   "signals": {k: float(v) for k, v in (getattr(c, "signals", None) or {}).items()}} for c in view.candidates]})
        return res

    # ------------------------------------------------------------------ audit
    def trace(self) -> Dict[str, Any]:
        """A JSON-serialisable audit trace.  Nothing in it is secret; every number can be recomputed from the ledger."""
        rep = self.ledger.verify()
        ev = []
        for i, r in enumerate(self.ledger.evidence_records()):
            cal = r.scores.calibration
            ev.append({"i": i, "evidence_id": r.evidence_id, "frame_id": int(r.meta.frame_id), "image_id": r.meta.image_sha256, "hash_kind": r.meta.hash_kind,
                       "provenance": r.provenance.value, "model_id": r.scores.model_id, "encoder_id": r.encoder_id,
                       "calibrated_vector_attached": r.scores.calibrated is not None,
                       "calibration_status": None if cal is None else getattr(getattr(cal, "status", None), "value", str(getattr(cal, "status", ""))),
                       "quality": float(r.quality.quality), "visibility": None if r.quality.visibility is None else float(r.quality.visibility),
                       "epistemic": r.uncertainty.epistemic, "ood_score": r.uncertainty.ood_score, "p_correct": r.uncertainty.p_correct})
        snaps = [{"index": s.index, "ledger_count": s.ledger_count, "ledger_head": s.ledger_head, "n_evidence": s.n_evidence, "belief_hash": s.belief_hash,
                  "rule_id": s.rule_id, "config_hash": s.config_hash, "top_class": self.system.classes.names[s.top_class], "p_top": float(s.p_top),
                  "n_eff": float(s.n_eff), "decision": s.decision.value, "reasons": list(s.decision_reasons), "revision": s.revision,
                  "contradiction": s.contradiction.get("kind") if isinstance(s.contradiction, dict) else None, "reliability": s.reliability.value}
                 for s in self.engine.history]
        return {"format": TRACE_FORMAT, "session": self.id, "system": self.system.fingerprint_,
                "ledger": {"id": self.ledger.ledger_id, "count": len(self.ledger), "head": self.ledger.head, "verified": bool(rep.ok), "level": rep.level,
                           "unverified_image_bindings": int(rep.unverified_image_bindings)},
                "history_reconstructs_from_ledger": bool(self.engine.verify_history()), "evidence": ev, "snapshots": snaps, "spent": self.spent,
                "proposals": self.proposals, "forecasts": self.forecasts,
                "authority": {"ledger_admits": ["OBSERVED"], "forecasts": "PREDICTED: recorded here, never appended to the ledger",
                              "proposals": "INFERRED: recorded here, never appended to the ledger; the decision comes from the belief rule",
                              "calibration": "no certificate loaded: every calibrated vector is UNVALIDATED"}}
