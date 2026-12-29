from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class ReferenceObject:
    name: str
    known_size: float               # metres (or any canonical unit)
    measured_size: float            # measured in image/scene units
    uncertainty: Optional[float] = None   # one-sigma uncertainty, same units as factor
    units: str = "m"

    def factor(self) -> float:
        if self.measured_size == 0:
            return float("nan")
        return float(self.known_size / self.measured_size)


@dataclass
class ScaleEstimate:
    factor: Optional[float]
    uncertainty: Optional[float]
    accepted: bool
    reason: str
    references_used: int = 0
    coverage: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScaleEvaluation:
    accepted_errors: List[float] = field(default_factory=list)
    all_errors: List[float] = field(default_factory=list)
    coverage: float = 0.0
    mae_accepted: Optional[float] = None
    mae_all: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _valid_size(value: Any) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and v > 0.0


def estimate_scale(references: Sequence[ReferenceObject], agreement_tol: float = 0.10) -> ScaleEstimate:
    """Estimate a scale factor from reference objects.

    Rules:
    * No reference, or a non-finite factor: abstain.
    * A reference with a non-positive or non-finite known/measured size is
      implausible: abstain. No magnitude limit is applied.
    * A single reference is always accepted (its uncertainty may be missing).
    * Two or more references with a missing, zero, negative or non-finite
      uncertainty: abstain ("missing uncertainty"); inverse-variance weights
      are undefined.
    * Two or more references that disagree beyond ``agreement_tol``: abstain.
    * Multiple references are combined with inverse-variance weights
      (weight = 1 / uncertainty**2), and the reported uncertainty is
      ``sqrt(1 / sum(1 / uncertainty**2))``.
    """
    refs = list(references)
    if not refs:
        return ScaleEstimate(None, None, False, "no reference object", 0)
    for r in refs:
        if not (_valid_size(r.known_size) and _valid_size(r.measured_size)):
            return ScaleEstimate(None, None, False, "implausible size", len(refs))
    factors = np.asarray([r.factor() for r in refs], dtype=float)
    if not np.all(np.isfinite(factors)):
        return ScaleEstimate(None, None, False, "non-finite reference factor", len(refs))
    if len(refs) == 1:
        r = refs[0]
        unc = None if r.uncertainty is None else float(r.uncertainty)
        if unc is not None and (not np.isfinite(unc) or unc < 0):
            return ScaleEstimate(None, None, False, "missing uncertainty", 1)
        return ScaleEstimate(float(factors[0]), unc, True, "single reference", 1)

    uncertainties = np.asarray(
        [np.nan if r.uncertainty is None else float(r.uncertainty) for r in refs], dtype=float)
    if (not np.all(np.isfinite(uncertainties))) or np.any(uncertainties <= 0.0):
        return ScaleEstimate(None, None, False, "missing uncertainty", len(refs))

    rel_spread = float(np.std(factors) / (np.mean(np.abs(factors)) + 1e-12))
    if rel_spread > agreement_tol:
        return ScaleEstimate(None, None, False, "references disagree", len(refs))

    weights = 1.0 / (uncertainties ** 2)
    f = float(np.sum(weights * factors) / np.sum(weights))
    unc = float(np.sqrt(1.0 / np.sum(weights)))
    return ScaleEstimate(f, unc, True, "references agree", len(refs))


def abstain_if_no_reference(references: Sequence[ReferenceObject]) -> ScaleEstimate:
    if not references:
        return ScaleEstimate(None, None, False, "no reference object", 0)
    return estimate_scale(references)


def evaluate_scale(estimates: Sequence[ScaleEstimate], ground_truth_factors: Sequence[float]) -> ScaleEvaluation:
    ev = ScaleEvaluation()
    for est, gt in zip(estimates, ground_truth_factors):
        err = float("nan") if est.factor is None else abs(est.factor - float(gt))
        ev.all_errors.append(err)
        if est.accepted:
            ev.accepted_errors.append(err)
    n = len(estimates)
    acc = len(ev.accepted_errors)
    ev.coverage = (acc / n) if n else 0.0
    ev.mae_accepted = float(np.nanmean(ev.accepted_errors)) if ev.accepted_errors else None
    ev.mae_all = float(np.nanmean(ev.all_errors)) if ev.all_errors else None
    return ev


def synthetic_scale_test(n: int = 100, noise: float = 0.05, seed: int = 0) -> ScaleEvaluation:
    rng = np.random.default_rng(seed)
    ests = []
    gts = []
    for _ in range(n):
        gt = float(rng.uniform(0.5, 2.0))
        if rng.random() < 0.3:
            refs = []
        else:
            refs = [ReferenceObject("r", gt * rng.normal(1.0, noise), rng.normal(1.0, noise) * (1.0 / gt), uncertainty=float(rng.uniform(0.01, 0.05)))]
            if rng.random() < 0.5:
                refs.append(ReferenceObject("r2", gt * rng.normal(1.0, noise), rng.normal(1.0, noise) * (1.0 / gt), uncertainty=float(rng.uniform(0.01, 0.05))))
        ests.append(estimate_scale(refs))
        gts.append(gt)
    return evaluate_scale(ests, gts)
