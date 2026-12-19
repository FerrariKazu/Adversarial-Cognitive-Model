"""Distribution-shift indicator: class-conditional Mahalanobis distance in feature space.

Fitted on TRAIN features only (shared, shrinkage-regularised covariance).  The flag threshold is a quantile of CALIB
scores.  This detects *feature-space atypicality*; it does not guarantee detection of semantic novelty and is
UNVALIDATED until a certificate (or an explicit shift benchmark) says otherwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.errors import LeakageError
from ..core.provenance import SplitRole


@dataclass
class ShiftDetector:
    means: np.ndarray               # (C,D)
    prec: np.ndarray                # (D,D)
    dim: int
    threshold: Optional[float] = None
    quantile: Optional[float] = None

    def score(self, x: np.ndarray) -> np.ndarray:
        """min over classes of squared Mahalanobis distance / D (≈1 for in-distribution Gaussian-like data)."""
        x = np.asarray(x, float)
        d = x[:, None, :] - self.means[None]                         # N,C,D
        m = np.einsum("ncd,de,nce->nc", d, self.prec, d)
        return m.min(1) / self.dim

    def calibrate_threshold(self, x_calib: np.ndarray, role: SplitRole, quantile: float = 0.95) -> "ShiftDetector":
        if role != SplitRole.CALIB:
            raise LeakageError("shift threshold must be set on CALIB rows")
        self.threshold, self.quantile = float(np.quantile(self.score(x_calib), quantile)), quantile
        return self

    def flag(self, x: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("threshold not calibrated")
        return self.score(x) > self.threshold

    def save(self, directory, prefix: str = "shift") -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{prefix}_means.npy", self.means)
        np.save(d / f"{prefix}_prec.npy", self.prec)
        (d / f"{prefix}.json").write_text(json.dumps({"dim": self.dim, "threshold": self.threshold, "quantile": self.quantile}, sort_keys=True), encoding="utf-8")

    @staticmethod
    def load(directory, prefix: str = "shift") -> "ShiftDetector":
        d = Path(directory)
        m = json.loads((d / f"{prefix}.json").read_text(encoding="utf-8"))
        return ShiftDetector(np.load(d / f"{prefix}_means.npy"), np.load(d / f"{prefix}_prec.npy"), int(m["dim"]), m["threshold"], m["quantile"])


def fit_shift_detector(x_train: np.ndarray, y_train: np.ndarray, role: SplitRole, shrinkage: float = 0.1) -> ShiftDetector:
    if role != SplitRole.TRAIN:
        raise LeakageError("shift detector statistics must come from TRAIN rows")
    x = np.asarray(x_train, float)
    C = int(y_train.max()) + 1
    D = x.shape[1]
    means = np.stack([x[y_train == c].mean(0) for c in range(C)])
    centred = x - means[y_train]
    cov = centred.T @ centred / max(len(x) - C, 1)
    cov = (1 - shrinkage) * cov + shrinkage * np.trace(cov) / D * np.eye(D)
    return ShiftDetector(means, np.linalg.inv(cov + 1e-8 * np.eye(D)), D)
