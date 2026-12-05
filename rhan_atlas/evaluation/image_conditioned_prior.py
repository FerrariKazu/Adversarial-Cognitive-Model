"""PROPOSED image-conditioned 64-query comparator (not approved, not primary).

This module is a **proposal**, not the approved comparator. ADR-016 §D-2 designates
the deterministic, image-independent prior-only detector
(:mod:`rhan_atlas.evaluation.prior_only`) as the primary comparator. This module
does not replace it, is not wired into the evaluator, and must not be used as the
gate comparator until the owner records a comparator decision and the
preregistration binds it.

Why it exists
-------------
The prior-only comparator is a fixed 8x8 box grid with a fixed score. It is
contract-compatible and exactly reproducible, but because it reads no pixels it
cannot localize: its AP50 is a floor, not a credible localization competitor.
A claim of the form "RHAN localizes better than a prior" is weak evidence when
the reference never looks at the image. This proposal supplies an
**image-conditioned, training-free** reference that still satisfies the S-05
64-candidate-per-frame contract.

Algorithm (deterministic, no learned head, no fitting)
------------------------------------------------------
1. A frozen DINOv2 ViT-B/14 checkpoint (verified hash) produces patch tokens for
   the frame. This module consumes those tokens; it never downloads or trains.
2. A fixed 8x8 tile grid divides the normalized frame into 64 boxes.
3. Each tile's score is the mean L2 norm of the patch tokens whose centre falls
   inside the tile, min-max normalized within the frame. High-energy feature
   regions therefore score above flat background tiles, so the ranking is
   image-dependent. This is a deliberately weak, training-free saliency proxy:
   it is a stronger floor than a constant prior, not a detector.
4. Category is the manifest's authoritative sequence assignment, exactly as for
   the prior-only comparator.
5. Exactly 64 candidates are emitted per frame, in canonical slot order.

It is still a *reference*: no detector training, no box regression, no
calibration, no NMS, no confidence floor. It is a stronger floor than a constant
prior and remains independent of the candidate's training and model selection.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.evaluation.detection import DetectionCandidate
from rhan_atlas.evaluation.g5_contract import FrameManifest
from rhan_atlas.serialization.canonical import sha256_bytes

IMAGE_CONDITIONED_IMPLEMENTATION_ID = "rhan-prior-grid-image-conditioned/v0-proposed"
QUERIES_PER_FRAME = 64
GRID = 8


def _boxes() -> tuple[tuple[float, float, float, float], ...]:
    return tuple(
        (col / GRID, row / GRID, (col + 1) / GRID, (row + 1) / GRID)
        for row in range(GRID)
        for col in range(GRID)
    )


def _as_patch_grid(features: np.ndarray) -> np.ndarray:
    """Accept (N, D) or (H, W, D) patch tokens and return (H, W, D)."""
    array = np.asarray(features, dtype=np.float64)
    if array.ndim == 3:
        return array
    if array.ndim == 2:
        n = array.shape[0]
        side = int(round(n**0.5))
        if side * side != n:
            raise ValueError("patch tokens must form a square grid")
        return array.reshape(side, side, array.shape[1])
    raise ValueError("patch features must be (N, D) or (H, W, D)")


def _tile_scores(patch_grid: np.ndarray) -> np.ndarray:
    h, w, dim = patch_grid.shape
    flat = patch_grid.reshape(-1, dim)
    if not np.all(np.isfinite(flat)):
        raise ValueError("patch features contain non-finite values")
    norms = np.linalg.norm(flat, axis=1)
    if not np.any(norms):
        raise ValueError("patch features contain only zero-norm tokens")
    energy = norms.reshape(h, w)

    # Patch centres in normalized [0, 1] coordinates.
    rows = (np.arange(h) + 0.5) / h
    cols = (np.arange(w) + 0.5) / w
    scores = np.zeros(GRID * GRID, dtype=np.float64)
    for index, (x0, y0, x1, y1) in enumerate(_boxes()):
        mask = (
            (rows[:, None] >= y0)
            & (rows[:, None] < y1)
            & (cols[None, :] >= x0)
            & (cols[None, :] < x1)
        )
        if not mask.any():
            continue
        scores[index] = float(energy[mask].mean())

    low, high = float(scores.min()), float(scores.max())
    if high > low:
        scores = (scores - low) / (high - low)
    else:
        scores = np.full_like(scores, 0.5)
    # Keep scores strictly positive and in (0, 1]; the ranking is unchanged.
    return 0.05 + 0.95 * scores


def image_conditioned_prior_candidates(
    frame_manifest: FrameManifest,
    *,
    patch_features: Mapping[tuple[str, str], np.ndarray],
    category_names: Sequence[str] = (),
) -> tuple[DetectionCandidate, ...]:
    """Emit exactly 64 image-conditioned candidates per manifest frame."""
    if not category_names and frame_manifest.sequence_categories is None:
        raise ValueError("category_names or manifest sequence_categories required")
    boxes = _boxes()
    out: list[DetectionCandidate] = []
    for frame in sorted(frame_manifest.frames, key=lambda f: f.key):
        key = (frame.sequence_id, frame.frame_id)
        if key not in patch_features:
            raise ValueError(f"missing patch features for frame {key}")
        scores = _tile_scores(_as_patch_grid(patch_features[key]))
        if frame_manifest.sequence_categories is not None:
            category = frame_manifest.sequence_categories.get(frame.sequence_id)
            if category is None:
                raise ValueError(f"sequence {frame.sequence_id!r} has no manifest category")
        else:
            category = category_names[0]
        for slot, (box, score) in enumerate(zip(boxes, scores)):
            out.append(
                DetectionCandidate(
                    box=box,
                    score=float(score),
                    category=category,
                    sequence_id=frame.sequence_id,
                    frame_id=frame.frame_id,
                    candidate_id=f"icprior-{slot:02d}",
                )
            )
    return tuple(out)


def implementation_sha256() -> str:
    """Content hash binding the proposed algorithm for review (not for freeze)."""
    import json

    body = {
        "implementation_id": IMAGE_CONDITIONED_IMPLEMENTATION_ID,
        "status": "PROPOSED_NOT_APPROVED_NOT_PRIMARY",
        "grid": GRID,
        "queries": QUERIES_PER_FRAME,
        "boxes": _boxes(),
        "score_rule": "mean patch-token L2 norm per tile, min-max normalized within frame to (0,1]",
        "image_dependent": True,
        "training": "none",
    }
    return sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


__all__ = [
    "GRID",
    "IMAGE_CONDITIONED_IMPLEMENTATION_ID",
    "QUERIES_PER_FRAME",
    "image_conditioned_prior_candidates",
    "implementation_sha256",
]
