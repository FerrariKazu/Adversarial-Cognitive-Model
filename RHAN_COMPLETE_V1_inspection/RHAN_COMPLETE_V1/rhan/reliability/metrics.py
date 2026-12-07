"""Calibration / uncertainty / selective-prediction metrics, with sequence-cluster confidence intervals.

All functions take plain numpy arrays.  ``probs`` rows must sum to 1.  Nothing here decides whether a
model is 'calibrated': that verdict belongs to ``certificate.certify`` against pre-frozen criteria.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..evaluation.stats import CI, cluster_bootstrap_ci


def softmax(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, np.float64) / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def nll_per_item(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0))


def brier_per_item(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1.0
    return ((probs - oh) ** 2).sum(1)


def entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(-1)


def confidence_and_correct(probs: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return probs.max(1), (probs.argmax(1) == y).astype(float)


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, mode: str = "equal_mass") -> float:
    """Expected calibration error (top-label). equal_mass bins are the default (robust to confidence pile-up near 1)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    n = len(conf)
    if n == 0:
        return float("nan")
    if mode == "equal_width":
        edges = np.linspace(0, 1, n_bins + 1)
        b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    else:
        order = np.argsort(conf, kind="stable")
        b = np.empty(n, int)
        b[order] = np.minimum(np.arange(n) * n_bins // n, n_bins - 1)
    out = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            out += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def reliability_curve(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Dict[str, np.ndarray]:
    order = np.argsort(conf, kind="stable")
    n = len(conf)
    b = np.empty(n, int)
    b[order] = np.minimum(np.arange(n) * n_bins // n, n_bins - 1)
    return {"conf": np.array([conf[b == k].mean() for k in range(n_bins) if (b == k).any()]),
            "acc": np.array([correct[b == k].mean() for k in range(n_bins) if (b == k).any()]),
            "count": np.array([(b == k).sum() for k in range(n_bins) if (b == k).any()])}


def classwise_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    C = probs.shape[1]
    return float(np.mean([ece(probs[:, c], (y == c).astype(float), n_bins) for c in range(C)]))


def risk_coverage(score: np.ndarray, correct: np.ndarray) -> Dict[str, np.ndarray]:
    """Selective-prediction curve: accept the most confident k predictions for k=1..n. ``score`` higher = more confident."""
    order = np.argsort(-score, kind="stable")
    err = 1.0 - np.asarray(correct, float)[order]
    k = np.arange(1, len(err) + 1)
    return {"coverage": k / len(err), "risk": np.cumsum(err) / k}


def aurc(score: np.ndarray, correct: np.ndarray) -> float:
    rc = risk_coverage(score, correct)
    return float(rc["risk"].mean())


def aurc_optimal(correct: np.ndarray) -> float:
    """AURC of an oracle ranker (all correct predictions ranked first) — the lower bound used to normalise AURC."""
    corr = np.sort(np.asarray(correct, float))[::-1]
    err = 1.0 - corr
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Mann-Whitney AUROC for detecting ``positive`` with higher ``score`` (ties get half credit)."""
    score, positive = np.asarray(score, float), np.asarray(positive).astype(bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration_report(probs: np.ndarray, y: np.ndarray, clusters: Sequence, n_bins: int = 15, n_boot: int = 1000, seed: int = 0,
                       raw_probs: Optional[np.ndarray] = None) -> Dict[str, CI]:
    """CIs (sequence-cluster bootstrap) for the metrics used by calibration certificates."""
    conf, corr = confidence_and_correct(probs, y)
    rep: Dict[str, CI] = {"accuracy": cluster_bootstrap_ci(corr, clusters, n_boot=n_boot, seed=seed),
                          "nll": cluster_bootstrap_ci(nll_per_item(probs, y), clusters, n_boot=n_boot, seed=seed),
                          "brier": cluster_bootstrap_ci(brier_per_item(probs, y), clusters, n_boot=n_boot, seed=seed)}
    rep["ece"] = _ece_ci(conf, corr, clusters, n_bins, n_boot, seed)
    if raw_probs is not None:
        d = nll_per_item(probs, y) - nll_per_item(raw_probs, y)
        rep["nll_minus_raw_nll"] = cluster_bootstrap_ci(d, clusters, n_boot=n_boot, seed=seed)
    return rep


def _ece_ci(conf, corr, clusters, n_bins, n_boot, seed, level: float = 0.95) -> CI:
    """Sequence-cluster percentile bootstrap of plug-in ECE. ECE is positively biased, so this interval can lie entirely above
    the point estimate; certificate criteria test the upper bound, which makes them conservative (never lenient)."""
    from ..core.seed import derive_seed
    uniq, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    G = len(uniq)
    members = [np.where(inv == g)[0] for g in range(G)]
    rng = np.random.default_rng(derive_seed("ece-boot", seed))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([members[g] for g in pick])
        vals.append(ece(conf[idx], corr[idx], n_bins))
    a = (1 - level) / 2
    return CI(ece(conf, corr, n_bins), float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), G, level)


def ece_with_ci(conf: np.ndarray, correct: np.ndarray, clusters: Sequence, n_bins: int = 15, n_boot: int = 300, seed: int = 0) -> CI:
    """ECE of any confidence-like score against a 0/1 outcome (e.g. an error predictor's p_correct), with a sequence-cluster bootstrap CI."""
    return _ece_ci(np.asarray(conf, float), np.asarray(correct, float), clusters, n_bins, n_boot, seed)
