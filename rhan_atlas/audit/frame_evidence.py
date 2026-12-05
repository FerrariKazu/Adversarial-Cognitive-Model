"""Single-valued frame predicate and evidential accounting (G5-H2-AMENDMENT-01).

The amendment defines a frame as *single-valued* when, after the audit's canonical
RGB decoding, every pixel has exactly the same RGB value. The test is exact: the
number of unique RGB pixel values must equal one. No similarity, entropy or texture
threshold is involved.

Single-valued frames stay in the acquired dataset, inventory and hash records, but
are non-evidential: they must not be comparison inputs for Stage A pHash or Stage B
DINOv2 matching. This module supplies only the predicate and the counting helpers;
it never changes a threshold, a Stage C rule, the closure, or the reservation.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image


def is_single_valued_array(rgb: np.ndarray) -> bool:
    """Exact test on a decoded RGB array (H, W, 3).

    Returns True iff every pixel has exactly the same RGB value, i.e. the array has
    exactly one unique RGB row. This is an equality test, not a similarity test.
    """
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("cannot classify an empty frame")
    flat = np.ascontiguousarray(array, dtype=np.uint8).reshape(-1, 3)
    # Exact and O(N): every pixel must equal the first pixel. (np.unique(axis=0)
    # is also exact but sorts 2M rows per frame, which is far too slow here.)
    return bool(np.all(flat == flat[0]))


def is_single_valued_rgb(image: Image.Image) -> bool:
    """Canonical RGB decode, then the exact single-valued test."""
    rgb = image.convert("RGB")
    rgb.load()
    return is_single_valued_array(np.asarray(rgb))


def summarise_evidence(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Count evidential and non-evidential frames from per-frame records.

    Each record needs ``side`` (``candidate``/``reference``), ``category``,
    ``sequence_id`` and ``non_evidential`` (bool). Returns, per side, frame counts
    by category and by sequence, plus the evidence-bearing count for every
    candidate sequence (including zero-evidence sequences).
    """
    sides = ("candidate", "reference")
    summary: dict[str, Any] = {
        side: {
            "frame_count": 0,
            "non_evidential_frame_count": 0,
            "evidential_frame_count": 0,
            "by_category": {},
            "by_sequence": {},
            "evidence_frames_by_sequence": {},
        }
        for side in sides
    }
    for record in records:
        side = str(record["side"])
        if side not in summary:
            raise ValueError(f"unknown side {side!r}")
        category = str(record["category"])
        sequence_id = str(record["sequence_id"])
        non_evidential = bool(record["non_evidential"])
        bucket = summary[side]
        bucket["frame_count"] += 1
        if non_evidential:
            bucket["non_evidential_frame_count"] += 1
        else:
            bucket["evidential_frame_count"] += 1
        cat = bucket["by_category"].setdefault(
            category, {"frame_count": 0, "non_evidential_frame_count": 0, "evidential_frame_count": 0}
        )
        cat["frame_count"] += 1
        cat["non_evidential_frame_count" if non_evidential else "evidential_frame_count"] += 1
        seq = bucket["by_sequence"].setdefault(
            sequence_id,
            {
                "category": category,
                "frame_count": 0,
                "non_evidential_frame_count": 0,
                "evidential_frame_count": 0,
            },
        )
        seq["frame_count"] += 1
        seq["non_evidential_frame_count" if non_evidential else "evidential_frame_count"] += 1
        bucket["evidence_frames_by_sequence"][sequence_id] = seq["evidential_frame_count"]
    return summary
