"""NON-NORMATIVE paired-sequence power and sample-size arithmetic for G5 planning.

ADR-014 requires a frozen calculation supplying every planning input before a
confirmatory experiment. This module provides the deterministic arithmetic only:

* it does **not** estimate variance, effect size, or discordance;
* it does **not** choose alpha, power, or the margin;
* it does **not** substitute for the missing Forge calculation and never adopts
  the reported ~1,300 sequences;
* nothing it returns is a frozen requirement until an owner-approved
  preregistration artifact records the inputs.

The calculation is the normal-approximation sample size for a paired mean
difference (per-sequence AP50 difference), two-sided test:

    n = ceil( ( (z_{1-alpha/2} + z_{power}) * sd / effect )^2 )

This is an approximation: it assumes the per-sequence differences are
approximately normal and independent across sequences, and ignores the
non-normality of a bounded AP50 difference. A preregistration that relies on it
must say so, and should be regenerated once pilot estimates of the per-sequence
difference distribution exist.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

POWER_MODEL_VERSION = "g5-paired-normal-approx-v1"


def paired_sequence_sample_size(
    *,
    effect: float,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Required number of paired sequences for a two-sided paired mean test."""
    if effect <= 0.0:
        raise ValueError("effect must be positive")
    if sd <= 0.0:
        raise ValueError("sd must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0,1)")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    raw = ((z_alpha + z_power) * sd / effect) ** 2
    n = int(math.ceil(raw))
    return {
        "model": POWER_MODEL_VERSION,
        "effect": effect,
        "sd": sd,
        "alpha": alpha,
        "power": power,
        "z_alpha_two_sided": z_alpha,
        "z_power": z_power,
        "raw_n": raw,
        "n_sequences": n,
        "assumptions": [
            "paired per-sequence differences",
            "independent sequences (sequence is the sampling unit)",
            "approximately normal per-sequence differences",
            "two-sided test, no multiplicity adjustment",
        ],
        "frozen": False,
        "status": "planning arithmetic only; not a frozen sample-size requirement",
    }


def margin_based_sample_size(
    *,
    expected_effect: float,
    margin: float,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Sequences needed to establish that the true effect exceeds a margin.

    This is the design implied by an acceptance rule of the form
    "lower confidence bound of the effect > margin". The quantity that must be
    separated from zero is therefore ``expected_effect - margin``, not
    ``expected_effect``. A one-sided test at level ``alpha`` is used, because the
    gate is directional (superiority over the comparator).

    Using the two-sided, margin-free design instead understates the required
    sample size by a factor of roughly 4 when the margin equals half the expected
    effect.
    """
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    if expected_effect <= margin:
        raise ValueError("expected_effect must exceed the margin")
    if sd <= 0.0:
        raise ValueError("sd must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0,1)")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha)
    z_power = NormalDist().inv_cdf(power)
    planning_gap = expected_effect - margin
    raw = ((z_alpha + z_power) * sd / planning_gap) ** 2
    n = int(math.ceil(raw))
    return {
        "model": POWER_MODEL_VERSION,
        "design": "one-sided test of effect > margin",
        "expected_effect": expected_effect,
        "margin": margin,
        "planning_gap": planning_gap,
        "sd": sd,
        "alpha": alpha,
        "power": power,
        "z_alpha_one_sided": z_alpha,
        "z_power": z_power,
        "raw_n": raw,
        "n_sequences": n,
        "assumptions": [
            "paired per-sequence differences",
            "independent sequences (sequence is the sampling unit)",
            "approximately normal per-sequence differences",
            "one-sided directional test at level alpha",
            "the bootstrap lower bound behaves like a normal lower bound",
        ],
        "frozen": False,
        "status": "planning arithmetic only; not a frozen sample-size requirement",
    }


def achieved_power(
    *,
    n_sequences: int,
    effect: float,
    sd: float,
    alpha: float = 0.05,
) -> float:
    """Two-sided power implied by ``n_sequences`` under the same approximation."""
    if n_sequences < 2:
        raise ValueError("n_sequences must be >= 2")
    if effect <= 0.0 or sd <= 0.0:
        raise ValueError("effect and sd must be positive")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z = effect * math.sqrt(n_sequences) / sd - z_alpha
    return float(NormalDist().cdf(z))


def minimum_detectable_effect(
    *,
    n_sequences: int,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Smallest paired effect detectable at the given n, sd, alpha and power."""
    if n_sequences < 2:
        raise ValueError("n_sequences must be >= 2")
    if sd <= 0.0:
        raise ValueError("sd must be positive")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    return float((z_alpha + z_power) * sd / math.sqrt(n_sequences))


def inflate_for_clustering(n_sequences: int, design_effect: float) -> int:
    """Inflate a sequence count by a design effect, rounded up."""
    if n_sequences < 1:
        raise ValueError("n_sequences must be positive")
    if design_effect < 1.0:
        raise ValueError("design_effect must be >= 1")
    return int(math.ceil(n_sequences * design_effect))


def apply_exclusions(n_sequences: int, expected_exclusion_rate: float) -> int:
    """Sequences to construct so that ``n_sequences`` analysable ones remain."""
    if n_sequences < 1:
        raise ValueError("n_sequences must be positive")
    if not (0.0 <= expected_exclusion_rate < 1.0):
        raise ValueError("expected_exclusion_rate must be in [0,1)")
    return int(math.ceil(n_sequences / (1.0 - expected_exclusion_rate)))
