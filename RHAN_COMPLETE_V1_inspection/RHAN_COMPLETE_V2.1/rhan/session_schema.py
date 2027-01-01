"""Offline demo session schema (H).

A session document is a single JSON file that the static viewer loads. It contains observed geometry, hypothesis geometry, uncertainty, ledger citations and a gate board. Hypothesis and scale code (F, G) write to this schema.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "rhan-session/1"


@dataclass
class ObservedGeometry:
    id: str = "observed"
    format: str = "points"          # points | mesh | splat
    points: Optional[List[List[float]]] = None
    vertices: Optional[List[List[float]]] = None
    faces: Optional[List[List[int]]] = None
    colors: Optional[List[int]] = None
    url: Optional[str] = None       # a file beside the session, e.g. a splat scene
    provenance: str = "OBSERVED"
    license_tag: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ObservedGeometry":
        return ObservedGeometry(**{k: v for k, v in d.items() if k in ObservedGeometry.__dataclass_fields__})


@dataclass
class HypothesisGeometry:
    backend: str
    label: str = "hypothesis"
    geometry: Dict[str, Any] = field(default_factory=dict)
    provenance: str = "PREDICTED"
    score: Optional[float] = None
    visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HypothesisGeometry":
        return HypothesisGeometry(**{k: v for k, v in d.items() if k in HypothesisGeometry.__dataclass_fields__})


@dataclass
class Uncertainty:
    per_point: Optional[List[float]] = None
    per_hypothesis: Optional[Dict[str, float]] = None
    note: str = "UNVALIDATED unless a calibration certificate is attached"

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Uncertainty":
        return Uncertainty(**{k: v for k, v in d.items() if k in Uncertainty.__dataclass_fields__})


@dataclass
class LedgerCitation:
    index: int
    kind: str
    hash: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "LedgerCitation":
        return LedgerCitation(**{k: v for k, v in d.items() if k in LedgerCitation.__dataclass_fields__})


@dataclass
class GateResult:
    gate: str
    status: str                 # PASS | FAIL | INCONCLUSIVE | BLOCKED
    value: Optional[float] = None
    threshold: Optional[float] = None
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "GateResult":
        return GateResult(**{k: v for k, v in d.items() if k in GateResult.__dataclass_fields__})


@dataclass
class Session:
    schema_version: str = SCHEMA_VERSION
    session_id: str = ""
    created_at: Optional[str] = None
    observed_geometry: List[ObservedGeometry] = field(default_factory=list)
    hypotheses: List[HypothesisGeometry] = field(default_factory=list)
    uncertainty: Optional[Uncertainty] = None
    why: List[LedgerCitation] = field(default_factory=list)
    gate_board: List[GateResult] = field(default_factory=list)
    scale: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "observed_geometry": [g.to_dict() for g in self.observed_geometry],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "uncertainty": None if self.uncertainty is None else self.uncertainty.to_dict(),
            "why": [w.to_dict() for w in self.why],
            "gate_board": [g.to_dict() for g in self.gate_board],
            "scale": self.scale,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Session":
        return Session(
            schema_version=d.get("schema_version", SCHEMA_VERSION),
            session_id=d.get("session_id", ""),
            created_at=d.get("created_at"),
            observed_geometry=[ObservedGeometry.from_dict(x) for x in d.get("observed_geometry", [])],
            hypotheses=[HypothesisGeometry.from_dict(x) for x in d.get("hypotheses", [])],
            uncertainty=None if d.get("uncertainty") is None else Uncertainty.from_dict(d["uncertainty"]),
            why=[LedgerCitation.from_dict(x) for x in d.get("why", [])],
            gate_board=[GateResult.from_dict(x) for x in d.get("gate_board", [])],
            scale=d.get("scale"),
            metadata=d.get("metadata", {}),
        )


def validate_session(doc: Any) -> None:
    if not isinstance(doc, dict):
        raise ValueError("session must be a JSON object")
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    if not isinstance(doc.get("session_id"), str):
        raise ValueError("session_id must be a string")
    for key in ("observed_geometry", "hypotheses", "why", "gate_board"):
        if not isinstance(doc.get(key, []), list):
            raise ValueError(f"{key} must be a list")
    if doc.get("uncertainty") is not None and not isinstance(doc.get("uncertainty"), dict):
        raise ValueError("uncertainty must be an object or null")
    if doc.get("scale") is not None and not isinstance(doc.get("scale"), dict):
        raise ValueError("scale must be an object or null")
    if doc.get("metadata", {}) is None or not isinstance(doc.get("metadata", {}), dict):
        raise ValueError("metadata must be an object")
    for h in doc.get("hypotheses", []):
        if h.get("provenance") != "PREDICTED":
            raise ValueError("hypothesis provenance must be PREDICTED")
    for g in doc.get("gate_board", []):
        if g.get("status") not in ("PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"):
            raise ValueError("gate status must be PASS, FAIL, INCONCLUSIVE or BLOCKED")


def save_session(session: Session | Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = session.to_dict() if isinstance(session, Session) else session
    validate_session(doc)
    p.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return p


def load_session(path: str | Path) -> Session:
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    validate_session(doc)
    return Session.from_dict(doc)