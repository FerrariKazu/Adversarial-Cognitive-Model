"""W6 typed interface: what the controller may be told and what it may propose.

AUTHORITY BOUNDARY (enforced in code, tested):
* The controller's input is an immutable, summarised snapshot (no raw images, no tensors, no ledger handle, no labels).
* Its output is a ``Proposal`` — provenance INFERRED, a choice among offered actions plus untrusted free text.  A proposal has no
  route to the evidence ledger (``as_evidence_record`` raises) and no authority over the belief or the final decision: the terminal
  accept/abstain decision is computed from the belief by W3 (``terminal_decision``), never by the controller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from ..core.errors import ProvenanceError
from ..core.hashing import sha256_obj
from ..core.provenance import Provenance

ALLOWED_KINDS = ("observe", "stop", "run_experiment", "none")
Target = Union[int, str, None]
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
MAX_RATIONALE = 400
MAX_NAME = 48


def clean_text(s: Any, limit: int) -> str:
    """Printable, bounded text. Free text from any source is data: truncated, control characters removed."""
    t = _CTRL.sub("", str(s))
    return t[:limit]


@dataclass(frozen=True)
class CandidateSummary:
    cid: int
    cost: float
    novelty: float
    gain_per_cost: Optional[float] = None
    signals: Tuple[Tuple[str, float], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {"cid": self.cid, "cost": round(self.cost, 6), "novelty": round(self.novelty, 6),
                "gain_per_cost": None if self.gain_per_cost is None else round(self.gain_per_cost, 6),
                "signals": {k: round(v, 6) for k, v in self.signals}}


@dataclass(frozen=True)
class BeliefSummary:
    top: Tuple[Tuple[str, float], ...]           # (class name, probability), best first
    entropy: float
    n_eff: float
    decision: str                                # what W3's terminal rule would output NOW: "ACCEPT" | "ABSTAIN"
    reliability: str = "UNVALIDATED"             # beliefs are unvalidated unless a certificate says otherwise

    def to_dict(self) -> Dict[str, Any]:
        return {"top": [[n, round(p, 6)] for n, p in self.top], "entropy": round(self.entropy, 6), "n_eff": round(self.n_eff, 6),
                "decision": self.decision, "reliability": self.reliability}


@dataclass(frozen=True)
class EvidenceSummary:
    n_records: int
    provenance: str
    mean_quality: float
    mean_visibility: float
    min_pose_gap: float

    def to_dict(self) -> Dict[str, Any]:
        return {"n_records": self.n_records, "provenance": self.provenance, "mean_quality": round(self.mean_quality, 6),
                "mean_visibility": round(self.mean_visibility, 6), "min_pose_gap": round(self.min_pose_gap, 6)}


@dataclass(frozen=True)
class BudgetSummary:
    remaining_cost: float
    remaining_steps: int
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {"remaining_cost": round(self.remaining_cost, 6), "remaining_steps": self.remaining_steps, "step": self.step}


@dataclass(frozen=True)
class ExperimentSummary:
    eid: str
    cost: float
    expected_gain: Optional[float] = None
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"eid": self.eid, "cost": round(self.cost, 6), "expected_gain": None if self.expected_gain is None else round(self.expected_gain, 6),
                "description": clean_text(self.description, 120)}


@dataclass(frozen=True)
class HypothesisSummary:
    hid: str
    probability: float
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"hid": self.hid, "probability": round(self.probability, 6), "description": clean_text(self.description, 120)}


@dataclass(frozen=True)
class ControllerInput:
    episode_key: str
    belief: BeliefSummary
    evidence: EvidenceSummary
    budget: BudgetSummary
    candidates: Tuple[CandidateSummary, ...]
    experiments: Tuple[ExperimentSummary, ...] = ()
    hypotheses: Tuple[HypothesisSummary, ...] = ()
    capabilities: Tuple[str, ...] = ("observe", "stop")

    def to_dict(self) -> Dict[str, Any]:
        return {"episode": clean_text(self.episode_key, MAX_NAME), "belief": self.belief.to_dict(), "evidence": self.evidence.to_dict(),
                "budget": self.budget.to_dict(), "candidates": [c.to_dict() for c in self.candidates],
                "experiments": [e.to_dict() for e in self.experiments], "hypotheses": [h.to_dict() for h in self.hypotheses],
                "capabilities": list(self.capabilities)}

    def content_hash(self) -> str:
        return sha256_obj(self.to_dict())[:20]


@dataclass(frozen=True)
class Proposal:
    kind: str
    target: Target = None
    rationale: str = ""                 # UNTRUSTED free text: stored for audit, never executed or parsed for commands
    confidence: Optional[float] = None  # self-reported by the proposer; NOT a probability; never used by the system
    source: str = "unknown"
    provenance: Provenance = Provenance.INFERRED
    trace: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.provenance != Provenance.INFERRED:
            raise ProvenanceError("a Proposal is INFERRED by construction")

    def as_evidence_record(self):
        raise ProvenanceError("a controller proposal is never evidence")


@dataclass(frozen=True)
class ControllerDecision:
    proposal: Proposal                    # the proposal that will be executed (validated primary, or the deterministic fallback)
    fallback_used: bool
    reason: str                           # why the fallback was used ("" if the primary proposal was accepted)
    primary: Optional[Proposal]           # what the primary proposed (even if rejected), for audit
    input_hash: str
    fail_closed: bool = False
