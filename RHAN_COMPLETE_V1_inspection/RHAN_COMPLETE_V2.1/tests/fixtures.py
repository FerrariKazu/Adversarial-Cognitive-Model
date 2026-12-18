"""Synthetic fixtures shared by tests (CPU only, no data)."""
from __future__ import annotations
import numpy as np
from rhan.core import (CameraView, ClassSpace, EvidenceRecord, ObservationMeta, QualityAssessment, ScoreSet, Uncertainty)
from rhan.ledger.binding import hash_file_bytes

CLASSES = ClassSpace(tuple(f"c{i}" for i in range(5)))


def cam(az: float, el: float = 0.3, dist: float = 3.0) -> CameraView:
    c = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = -c / np.linalg.norm(c)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return CameraView.from_matrices(R, -R @ c)


def make_record(label: int, seq: str = "s0", frame: int = 0, strength: float = 3.0, noise: float = 1.0, seed: int = 0,
                az: float = 0.0, quality: float = 1.0, payload: bytes | None = None, C: int = 5, model_id: str = "head0",
                object_id: str | None = "obj0") -> tuple[EvidenceRecord, bytes]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, noise, C)
    logits[label] += strength
    payload = payload if payload is not None else f"{seq}|{frame}|{seed}".encode() * 4
    meta = ObservationMeta("synthetic", seq, frame, hash_file_bytes(payload), "file_bytes", float(frame), cam(az), (224, 224))
    sc = ScoreSet(logits, CLASSES.space_id, model_id)
    rec = EvidenceRecord(meta, sc, Uncertainty.from_probs(sc.normalized()), QualityAssessment(quality=quality),
                         None, object_id, encoder_id="enc0")
    return rec, payload
