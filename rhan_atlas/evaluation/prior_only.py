"""Deterministic, image-independent prior-only comparator.

This is the primary comparator named in the G5 evaluation contract §3.8. It is
not a detector: it emits a fixed 64-box prior grid per frame, with a fixed prior
score, and the manifest's category assignment. It reads no pixels and no model,
so it is exactly reproducible and cannot be improved by seeing outcomes.

The point is contract compatibility, not accuracy. It satisfies S-05's
"exactly 64 candidates per frame" requirement so the paired comparison against
the RHAN candidate is defined. Its AP50 is expected to be low; that is the
baseline the candidate must beat by the frozen margin.

Not training, not holdout access, not G5 evidence.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from rhan_atlas.evaluation.detection import DetectionCandidate
from rhan_atlas.evaluation.g5_contract import FrameManifest
from rhan_atlas.serialization.canonical import sha256_bytes

PRIOR_ONLY_IMPLEMENTATION_ID = "rhan-prior-only-detector/v1"
QUERIES_PER_FRAME = 64
GRID = 8  # 8 x 8 == 64 fixed tiles


def prior_only_boxes() -> tuple[tuple[float, float, float, float], ...]:
    """The fixed 8x8 normalized tile grid, in canonical slot order."""
    boxes = []
    for row in range(GRID):
        for col in range(GRID):
            boxes.append(
                (
                    col / GRID,
                    row / GRID,
                    (col + 1) / GRID,
                    (row + 1) / GRID,
                )
            )
    assert len(boxes) == QUERIES_PER_FRAME
    return tuple(boxes)


def prior_only_score(slot: int) -> float:
    """Fixed, image-independent prior score in (0, 1]."""
    if not 0 <= slot < QUERIES_PER_FRAME:
        raise ValueError("slot must be in 0..63")
    return 1.0 - slot / (2.0 * QUERIES_PER_FRAME)


def prior_only_candidates(
    frame_manifest: FrameManifest,
    *,
    category_names: Sequence[str] = (),
) -> tuple[DetectionCandidate, ...]:
    """Emit exactly 64 candidates per manifest frame, with no image input.

    Category is the manifest's authoritative sequence assignment when present;
    otherwise the first declared category. Nothing depends on frame content.
    """
    if not category_names and frame_manifest.sequence_categories is None:
        raise ValueError("category_names or manifest sequence_categories required")
    boxes = prior_only_boxes()
    out: list[DetectionCandidate] = []
    for frame in sorted(frame_manifest.frames, key=lambda f: f.key):
        if frame_manifest.sequence_categories is not None:
            category = frame_manifest.sequence_categories.get(frame.sequence_id)
            if category is None:
                raise ValueError(
                    f"sequence {frame.sequence_id!r} has no manifest category"
                )
        else:
            category = category_names[0]
        for slot, box in enumerate(boxes):
            out.append(
                DetectionCandidate(
                    box=box,
                    score=prior_only_score(slot),
                    category=category,
                    sequence_id=frame.sequence_id,
                    frame_id=frame.frame_id,
                    candidate_id=f"prior-{slot:02d}",
                )
            )
    return tuple(out)


def implementation_sha256() -> str:
    """Content hash binding the comparator algorithm for preregistration."""
    body = {
        "implementation_id": PRIOR_ONLY_IMPLEMENTATION_ID,
        "grid": GRID,
        "queries": QUERIES_PER_FRAME,
        "boxes": prior_only_boxes(),
        "score_rule": "1 - slot / 128",
        "image_dependent": False,
    }
    import json

    return sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


__all__ = [
    "GRID",
    "PRIOR_ONLY_IMPLEMENTATION_ID",
    "QUERIES_PER_FRAME",
    "implementation_sha256",
    "prior_only_boxes",
    "prior_only_candidates",
    "prior_only_score",
]
