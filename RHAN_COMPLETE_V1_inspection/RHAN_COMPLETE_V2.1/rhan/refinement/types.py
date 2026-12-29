from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.hashing import sha256_obj, sha256_file, atomic_write_text
from ..core.provenance import SplitRole

CLEARED = "cleared"
RESEARCH_ONLY = "research_only"


def normalize_rights(tag: Optional[str]) -> str:
    if tag in (CLEARED, RESEARCH_ONLY):
        return tag
    return RESEARCH_ONLY


def most_restricted(tags: Sequence[Optional[str]]) -> str:
    norm = [normalize_rights(t) for t in tags]
    if RESEARCH_ONLY in norm:
        return RESEARCH_ONLY
    return CLEARED


@dataclass
class RightsTag:
    value: str

    def __post_init__(self):
        self.value = normalize_rights(self.value)


@dataclass
class RefinementPlan:
    calibrator: bool = True
    openset: bool = True
    class_stats: bool = True
    heads: bool = False
    seed: int = 0
    pool_parent: bool = True
    reference_set_id: Optional[str] = None
    margins_file: Optional[str] = None
    margins_sha256: Optional[str] = None
    refit_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RefinementBatch:
    batch_id: str
    parent_run_identity: str
    source: Dict[str, Any]
    rights_tag: str
    rows: List[Dict[str, Any]]
    splits: Dict[str, List[Any]]
    salt: str
    fractions: Dict[str, float]
    partition_hash_value: str
    content_hash: str
    identity_scheme: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "parent_run_identity": self.parent_run_identity,
            "source": self.source,
            "rights_tag": self.rights_tag,
            "rows": self.rows,
            "splits": {k: list(v) for k, v in self.splits.items()},
            "salt": self.salt,
            "fractions": self.fractions,
            "partition_hash": self.partition_hash_value,
            "content_hash": self.content_hash,
            "identity_scheme": self.identity_scheme,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RefinementBatch":
        return cls(
            batch_id=d["batch_id"],
            parent_run_identity=d["parent_run_identity"],
            source=d.get("source", {}),
            rights_tag=normalize_rights(d.get("rights_tag")),
            rows=list(d.get("rows", [])),
            splits={k: list(v) for k, v in d.get("splits", {}).items()},
            salt=d.get("salt", ""),
            fractions=d.get("fractions", {}),
            partition_hash_value=d.get("partition_hash", d.get("partition_hash_value", "")),
            content_hash=d.get("content_hash", ""),
            # Artifacts written before the scheme was recorded have no field: keep it None
            # (unknown) and verify them against the known schemes explicitly.
            identity_scheme=d.get("identity_scheme"),
        )


@dataclass
class ChildRun:
    child_run_id: str
    parent_run_identity: str
    parent_path: str
    inherited_rights: str
    dataset_licence_id: str
    batches: List[Dict[str, Any]]
    plan: Dict[str, Any]
    diff: Dict[str, Any]
    status: str = "planned"
    control_plane_note: Optional[str] = None
    refit_switches: Dict[str, bool] = field(default_factory=dict)
    pool_parent: bool = True
    reference_set_id: Optional[str] = None
    reference_set_hash: Optional[str] = None
    margins_spec_sha256: Optional[str] = None
    margins_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "child_run_id": self.child_run_id,
            "parent_run_identity": self.parent_run_identity,
            "parent_path": self.parent_path,
            "inherited_rights": self.inherited_rights,
            "dataset_licence_id": self.dataset_licence_id,
            "batches": self.batches,
            "plan": self.plan,
            "diff": self.diff,
            "status": self.status,
            "control_plane_note": self.control_plane_note,
            "refit_switches": self.refit_switches,
            "pool_parent": self.pool_parent,
            "reference_set_id": self.reference_set_id,
            "reference_set_hash": self.reference_set_hash,
            "margins_spec_sha256": self.margins_spec_sha256,
            "margins_source": self.margins_source,
            "reliability_status": "UNVALIDATED",
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ChildRun":
        return cls(
            child_run_id=d["child_run_id"],
            parent_run_identity=d["parent_run_identity"],
            parent_path=d.get("parent_path", ""),
            inherited_rights=normalize_rights(d.get("inherited_rights")),
            dataset_licence_id=d.get("dataset_licence_id", "unknown"),
            batches=list(d.get("batches", [])),
            plan=d.get("plan", {}),
            diff=d.get("diff", {}),
            status=d.get("status", "planned"),
            control_plane_note=d.get("control_plane_note"),
            refit_switches=d.get("refit_switches", {}),
            pool_parent=d.get("pool_parent", True),
            reference_set_id=d.get("reference_set_id"),
            reference_set_hash=d.get("reference_set_hash"),
            margins_spec_sha256=d.get("margins_spec_sha256"),
            margins_source=d.get("margins_source"),
        )


@dataclass
class PromotionDecision:
    child_run_id: str
    parent_run_identity: str
    decision: str
    reference_set_id: Optional[str] = None
    reference_set_hash: Optional[str] = None
    margins_spec_sha256: Optional[str] = None
    margins_source: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    reasons: List[str] = field(default_factory=list)
    timestamp: Optional[str] = None
    who: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "child_run_id": self.child_run_id,
            "parent_run_identity": self.parent_run_identity,
            "decision": self.decision,
            "reference_set_id": self.reference_set_id,
            "reference_set_hash": self.reference_set_hash,
            "margins_spec_sha256": self.margins_spec_sha256,
            "margins_source": self.margins_source,
            "metrics": self.metrics,
            "passed": self.passed,
            "reasons": self.reasons,
            "timestamp": self.timestamp,
            "who": self.who,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PromotionDecision":
        return cls(
            child_run_id=d["child_run_id"],
            parent_run_identity=d["parent_run_identity"],
            decision=d["decision"],
            reference_set_id=d.get("reference_set_id"),
            reference_set_hash=d.get("reference_set_hash"),
            margins_spec_sha256=d.get("margins_spec_sha256"),
            margins_source=d.get("margins_source"),
            metrics=d.get("metrics", {}),
            passed=bool(d.get("passed", False)),
            reasons=list(d.get("reasons", [])),
            timestamp=d.get("timestamp"),
            who=d.get("who", "unknown"),
        )


@dataclass
class ControlRoot:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)


@dataclass
class LockInfo:
    pid: int
    host: str
    time: str
    path: Path
