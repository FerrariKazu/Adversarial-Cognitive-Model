"""Adapter between RHAN evidence/belief objects and the Stage 1B multi-view semantic interface.

The Stage 1B interface specification was authored by the project as ``stage1b-v1`` (promoted from the earlier ``assumed-v0`` draft, which
was written from the task description alone).  The schema below is now the project's own spec; it is validated strictly so that any
mismatch fails loudly instead of silently mis-parsing.  Conformance against the bundled fixtures is exercised by
``run_conformance()`` and by ``tests/unit/test_stage1b_conformance.py``.  True compatibility with an external Stage 1B producer
remains unverified until fixtures from that producer are available.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence

import numpy as np

from ..core.errors import ConfigError
from ..core.provenance import Decision, Provenance
from ..core.types import ClassSpace, EvidenceRecord, ObservationMeta, QualityAssessment, ScoreSet

if TYPE_CHECKING:        # avoids a belief<->evidence import cycle
    from ..belief.engine import BeliefSnapshot

SCHEMA_VERSION = "stage1b-v1"
REQUIRED_VIEW_FIELDS = ("view_id", "sequence_id", "frame_id", "image_sha256", "logits", "model_id")
REQUIRED_DECISION_FIELDS = ("schema", "label", "top_label", "belief", "belief_kind", "n_eff", "n_evidence",
                           "decision", "abstain", "request_more_evidence", "reasons", "ledger_head")


def validate_view_output(d: Mapping[str, Any], n_classes: int) -> None:
    missing = [k for k in REQUIRED_VIEW_FIELDS if k not in d]
    if missing:
        raise ConfigError(f"Stage 1B view output ({SCHEMA_VERSION}) missing fields: {missing}")
    lg = np.asarray(d["logits"], float)
    if lg.shape != (n_classes,) or not np.all(np.isfinite(lg)):
        raise ConfigError(f"view {d['view_id']!r}: logits must be {n_classes} finite numbers")
    if len(str(d["image_sha256"])) != 64:
        raise ConfigError(f"view {d['view_id']!r}: image_sha256 must be a 64-hex digest")


def records_from_view_outputs(views: Sequence[Mapping[str, Any]], classes: ClassSpace, label_space_id: str, encoder_id: str = "stage1b",
                              source_id: str = "stage1b") -> List[EvidenceRecord]:
    """Per-view outputs -> OBSERVED evidence records. Scores are carried as raw logits; NO calibration is claimed."""
    out = []
    for d in views:
        validate_view_output(d, len(classes.names))
        meta = ObservationMeta(source_id, str(d["sequence_id"]), int(d["frame_id"]), str(d["image_sha256"]),
                               extra={"stage1b_view_id": str(d["view_id"]), "schema": SCHEMA_VERSION, "mask_source": "NONE"})
        q = QualityAssessment(float(np.clip(d.get("quality", 1.0), 0, 1)), method="stage1b-supplied" if "quality" in d else "none")
        out.append(EvidenceRecord(meta, ScoreSet(np.asarray(d["logits"], float), label_space_id, str(d["model_id"])), quality=q,
                                  object_id=d.get("object_id"), provenance=Provenance.OBSERVED,
                                  provenance_note=f"stage1b-adapter {SCHEMA_VERSION}", encoder_id=encoder_id))
    return out


def decision_to_stage1b(snap: "BeliefSnapshot", classes: ClassSpace) -> Dict[str, Any]:
    """Belief snapshot -> a plain dict. Confidence is reported as an UNVALIDATED belief score, never as a calibrated probability."""
    return {"schema": SCHEMA_VERSION,
            "label": None if snap.accepted_class is None else classes.names[snap.accepted_class],
            "top_label": classes.names[snap.top_class], "belief": {n: float(p) for n, p in zip(classes.names, snap.belief)},
            "belief_kind": f"belief-score-{snap.reliability.value}", "n_eff": float(snap.n_eff), "n_evidence": int(snap.n_evidence),
            "decision": snap.decision.value, "abstain": snap.decision == Decision.ABSTAIN,
            "request_more_evidence": snap.decision == Decision.REQUEST_EVIDENCE, "reasons": list(snap.decision_reasons),
            "ledger_head": snap.ledger_head}


# ------------------------------------------------------------------------------------------------------------------ conformance
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "stage1b"


def _load_fixture(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text())


def validate_decision_output(d: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED_DECISION_FIELDS if k not in d]
    if missing:
        raise ConfigError(f"Stage 1B decision output ({SCHEMA_VERSION}) missing fields: {missing}")
    if d["schema"] != SCHEMA_VERSION:
        raise ConfigError(f"Stage 1B decision output schema mismatch: {d['schema']!r} != {SCHEMA_VERSION!r}")
    if not isinstance(d["belief"], Mapping):
        raise ConfigError("Stage 1B decision output: 'belief' must be an object")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d["belief"].values()):
        raise ConfigError("Stage 1B decision output: 'belief' values must be numbers")
    if not isinstance(d["reasons"], list):
        raise ConfigError("Stage 1B decision output: 'reasons' must be a list")
    if not isinstance(d["abstain"], bool) or not isinstance(d["request_more_evidence"], bool):
        raise ConfigError("Stage 1B decision output: 'abstain' and 'request_more_evidence' must be booleans")
    if not isinstance(d["n_evidence"], int):
        raise ConfigError("Stage 1B decision output: 'n_evidence' must be an int")


def run_conformance() -> bool:
    """Validate the bundled fixtures against the schema. Returns True on success, raises on failure."""
    try:
        valid_view = _load_fixture("view_output_valid.json")
        validate_view_output(valid_view, len(valid_view["logits"]))
        invalid_views = sorted(p.name for p in FIXTURES_DIR.glob("view_output_invalid_*.json"))
        for name in invalid_views:
            try:
                validate_view_output(_load_fixture(name), 6)
            except ConfigError:
                continue
            return False
        valid_decision = _load_fixture("decision_output_valid.json")
        validate_decision_output(valid_decision)
    except (OSError, ValueError, ConfigError):
        return False
    return True
