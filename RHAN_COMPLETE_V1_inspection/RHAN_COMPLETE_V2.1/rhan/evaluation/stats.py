"""Small, dependency-light statistics used by every gate and comparison.

All uncertainty here is *cluster-aware*: frames from one capture sequence are strongly dependent, so
confidence intervals resample whole sequences (never frames).  A frame-level bootstrap would understate
uncertainty and is deliberately not provided.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

from ..core.seed import derive_seed


@dataclass(frozen=True)
class CI:
    estimate: float
    lo: float
    hi: float
    n_clusters: int
    level: float = 0.95

    def __str__(self) -> str:
        return f"{self.estimate:.4f} [{self.lo:.4f}, {self.hi:.4f}] (n_clusters={self.n_clusters})"

    def to_dict(self) -> Dict[str, float]:
        return {"estimate": self.estimate, "lo": self.lo, "hi": self.hi, "n_clusters": self.n_clusters, "level": self.level}


def _groups(clusters: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    return uniq, inv


def cluster_bootstrap_ci(values: np.ndarray, clusters: Sequence, stat: str = "mean", n_boot: int = 2000, level: float = 0.95,
                         seed: int = 0) -> CI:
    """CI for the mean of per-item ``values`` resampling clusters with replacement."""
    v = np.asarray(values, float)
    uniq, inv = _groups(clusters)
    G = len(uniq)
    sums = np.bincount(inv, weights=v, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(derive_seed("cluster-boot", seed))
    idx = rng.integers(0, G, (n_boot, G))
    est = sums.sum() / cnts.sum()
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    a = (1 - level) / 2
    return CI(float(est), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a)), G, level)


def paired_cluster_bootstrap_diff(a: np.ndarray, b: np.ndarray, clusters: Sequence, n_boot: int = 2000, level: float = 0.95,
                                  seed: int = 0) -> CI:
    """CI for mean(a) - mean(b) on the SAME items (paired), resampling clusters."""
    return cluster_bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), clusters, n_boot=n_boot, level=level, seed=seed)


def design_effect(values: np.ndarray, clusters: Sequence) -> float:
    """Kish design effect 1 + (m-1)*ICC using the one-way ANOVA ICC estimate (floored at 0)."""
    v = np.asarray(values, float)
    uniq, inv = _groups(clusters)
    G = len(uniq)
    n = len(v)
    m = n / G
    gm = np.bincount(inv, weights=v, minlength=G) / np.bincount(inv, minlength=G)
    msb = m * ((gm - v.mean()) ** 2).sum() / max(G - 1, 1)
    msw = ((v - gm[inv]) ** 2).sum() / max(n - G, 1)
    icc = max((msb - msw) / (msb + (m - 1) * msw + 1e-12), 0.0)
    return float(1 + (m - 1) * icc)


def required_clusters_for_ci_halfwidth(values: np.ndarray, clusters: Sequence, halfwidth: float, level: float = 0.95) -> int:
    """Number of sequences needed for a mean-estimate CI half-width, from dev-set cluster variance (normal approx)."""
    from scipy.stats import norm
    v = np.asarray(values, float)
    uniq, inv = _groups(clusters)
    gm = np.bincount(inv, weights=v, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))
    s2 = gm.var(ddof=1) if len(gm) > 1 else float(v.var())
    z = norm.ppf(0.5 + level / 2)
    return int(np.ceil((z ** 2) * s2 / halfwidth ** 2))


def required_clusters_for_paired_difference(diffs: np.ndarray, clusters: Sequence, min_effect: float, alpha: float = 0.05,
                                            power: float = 0.8) -> int:
    """Sequences needed to detect a paired mean difference >= ``min_effect`` (two-sided z-test on cluster means)."""
    from scipy.stats import norm
    d = np.asarray(diffs, float)
    uniq, inv = _groups(clusters)
    gm = np.bincount(inv, weights=d, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))
    sd = gm.std(ddof=1) if len(gm) > 1 else float(d.std())
    return int(np.ceil(((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / min_effect) ** 2))
