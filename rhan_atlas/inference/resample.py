"""Systematic resampling with the normative ESS trigger."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.weights import effective_sample_size


@dataclass(frozen=True)
class ResampleResult:
    indices: tuple[int, ...]
    pre_ess: float
    post_ess: float
    uniform_draw: float | None
    resampled: bool
    reason: str
    status: str


def systematic_resample(
    weights: Sequence[float],
    rng: np.random.Generator,
    *,
    ess_fraction: float = 0.5,
    force: bool = False,
) -> ResampleResult:
    """Resample once when ``ESS < ess_fraction * N``.

    Exactly one uniform draw is consumed when resampling is triggered.  The
    caller owns the ``resampling_uniform`` RNG stream; this function never
    draws from any other stream.
    """

    values = tuple(float(value) for value in weights)
    count = len(values)
    if count == 0:
        raise ValidationError("at least one weight is required")
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValidationError("weights must be finite and non-negative")
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValidationError("weights must sum to 1")
    if not (0.0 < ess_fraction <= 1.0):
        raise ValidationError("ess_fraction must be in (0, 1]")

    ess = effective_sample_size(values)
    if ess <= 1.0 + 1e-9 and not force:
        return ResampleResult(
            indices=tuple(range(count)),
            pre_ess=ess,
            post_ess=ess,
            uniform_draw=None,
            resampled=False,
            reason="PARTICLE_DEPLETION",
            status="PARTICLE_DEPLETION",
        )

    threshold = ess_fraction * count
    if ess >= threshold and not force:
        return ResampleResult(
            indices=tuple(range(count)),
            pre_ess=ess,
            post_ess=ess,
            uniform_draw=None,
            resampled=False,
            reason="ESS_ABOVE_TRIGGER",
            status="OK",
        )

    draw = float(rng.random())
    cumulative = np.cumsum(np.asarray(values, dtype=np.float64))
    if cumulative[-1] < 1.0:
        cumulative[-1] = 1.0
    positions = (draw + np.arange(count, dtype=np.float64)) / count
    indices = np.searchsorted(cumulative, positions, side="right")
    indices = np.clip(indices, 0, count - 1)
    return ResampleResult(
        indices=tuple(int(index) for index in indices),
        pre_ess=ess,
        post_ess=float(count),
        uniform_draw=draw,
        resampled=True,
        reason="ESS_BELOW_TRIGGER",
        status="OK",
    )


__all__ = ["ResampleResult", "systematic_resample"]
