"""Adapter between RHAN evidence/belief objects and the active Stage 1B multi-view semantic interface.

STATUS: the Stage 1B interface specification was NOT available when this bundle was built (BLOCKERS B-001).  The schema below
(``assumed-v0``) is therefore an ASSUMPTION written from the task description (per-view class scores in, belief + decision out).
The adapter validates it strictly so that any mismatch fails loudly instead of silently mis-parsing; replace the schema
constants (and add a conformance test against real Stage 1B fixtures) when the spec is provided.  No claim of Stage 1B
compatibility is made until that test exists and passes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence

import numpy as np

from ..core.errors import ConfigError
from ..core.provenance import Decision, Provenance
from ..core.types import ClassSpace, EvidenceRecord, ObservationMeta, QualityAssessment, ScoreSet

if TYPE_CHECKING:        # avoids a belief<->evidence import cycle
    from ..belief.engine import BeliefSnapshot

SCHEMA_VERSION = "assumed-v0"
REQUIRED_VIEW_FIELDS = ("view_id", "sequence_id", "frame_id", "image_sha256", "logits", "model_id")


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
