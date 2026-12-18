"""Dependence estimation between observations.

The integrator needs, for every pair of (de-duplicated) observations, a dependence coefficient
rho_ij in [0, rho_max] meaning "how correlated is the *noise* of the two evidence scores around the
common signal".  Covariates available for a pair:

  cos_feat       cosine similarity of (mean-centred) visual features           -> shared latent structure / near-duplicates
  view_sim       exp(-angle between optical axes / sigma)                      -> viewpoint similarity
  temporal_prox  exp(-|delta frame| / tau)                                    -> temporal adjacency / repeated observation
  same_sequence  1 if same sequence id                                        -> shared capture conditions
  same_object    1 if same object id                                          -> object-instance dependence
  box_overlap    IoU of normalised boxes (if available)                       -> spatial overlap

Two operating statuses (always reported):
  HEURISTIC_UNFITTED   coefficients are documented *priors*, NOT empirically calibrated
  FITTED               coefficients estimated by ``fit_dependence`` on a named development partition,
                       with bootstrap intervals for rho

Exact duplicates (same image hash / dedup key) never reach this module: the integrator merges them
first (rho = 1 by definition of the duplicate semantics).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.config import BaseConfig
from ..core.hashing import atomic_write_text
from ..core.seed import derive_seed
from ..core.types import EvidenceRecord, viewpoint_angle

COV_NAMES = ("cos_feat", "view_sim", "temporal_prox", "same_sequence", "same_object", "box_overlap")
N_COV = len(COV_NAMES)

# Documented PRIOR coefficients (logistic).  They encode only "more similar => more dependent"; the
# magnitudes are conventions, not estimates.  Use fit_dependence() to replace them.
HEURISTIC_COEF = np.array([-4.5, 4.0, 3.0, 3.0, 0.5, 0.5, 1.0], dtype=np.float64)  # bias, then COV_NAMES


@dataclass(frozen=True)
class DependenceConfig(BaseConfig):
    view_sigma_rad: float = 0.35
    temporal_tau_frames: float = 3.0
    rho_max: float = 0.999
    bound: str = "point"        # "point" | "upper" (conservative: use the bootstrap upper interval)
    # Structural safeguard, independent of any fitted curve: two observations of the SAME frame of the SAME sequence, with the same camera and
    # (nearly) identical features, are re-observations of one view (re-encoded, resized, test-time-augmented ...).  Their noise is shared by
    # definition, so rho = rho_max.  A fitted logistic curve cannot be trusted at that corner when the fit data contains no such pairs.
    near_duplicate_override: bool = True
    near_duplicate_cos: float = 0.995
    near_duplicate_view: float = 0.99
    near_duplicate_time: float = 0.99      # exp(-|dframe|/tau) >= this  <=>  same frame index (for any tau up to ~100 frames)

    def validate(self) -> None:
        assert 0 < self.rho_max < 1 and self.bound in ("point", "upper")


@dataclass
class DependenceEstimate:
    rho: np.ndarray               # (K,K) point estimate, symmetric, unit diagonal
    rho_lo: np.ndarray
    rho_hi: np.ndarray
    status: str                   # HEURISTIC_UNFITTED | FITTED
    limitations: List[str] = field(default_factory=list)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def pair_covariates(a: EvidenceRecord, b: EvidenceRecord, fa: Optional[np.ndarray], fb: Optional[np.ndarray],
                    cfg: DependenceConfig, feature_mean: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
    miss: List[str] = []
    if fa is not None and fb is not None:
        x, y = np.asarray(fa, np.float64), np.asarray(fb, np.float64)
        if feature_mean is not None:
            x, y = x - feature_mean, y - feature_mean
        den = np.linalg.norm(x) * np.linalg.norm(y)
        cos = float(np.clip(np.dot(x, y) / den, -1, 1)) if den > 0 else 0.0
        cos = max(cos, 0.0)
    else:
        cos = 0.0
        miss.append("features")
    if a.meta.camera is not None and b.meta.camera is not None:
        vs = float(np.exp(-viewpoint_angle(a.meta.camera, b.meta.camera) / cfg.view_sigma_rad))
    else:
        vs = 0.0
        miss.append("camera")
    same_seq = float(a.meta.sequence_id == b.meta.sequence_id)
    tp = float(np.exp(-abs(a.meta.frame_id - b.meta.frame_id) / cfg.temporal_tau_frames)) if same_seq else 0.0
    same_obj = float(a.object_id is not None and a.object_id == b.object_id)
    ov = _iou(a.meta.extra.get("box"), b.meta.extra.get("box"))
    if a.meta.extra.get("box") is None or b.meta.extra.get("box") is None:
        miss.append("box")
    return np.array([cos, vs, tp, same_seq, same_obj, ov], dtype=np.float64), miss


class DependenceModel:
    def __init__(self, cfg: DependenceConfig = DependenceConfig(), coef: Optional[np.ndarray] = None,
                 boot: Optional[np.ndarray] = None, status: str = "HEURISTIC_UNFITTED",
                 fit_info: Optional[Dict[str, Any]] = None, feature_mean: Optional[np.ndarray] = None):
        self.cfg = cfg
        self.coef = np.asarray(HEURISTIC_COEF if coef is None else coef, dtype=np.float64)
        self.boot = boot
        self.status = status if coef is not None or status != "FITTED" else "HEURISTIC_UNFITTED"
        self.fit_info = fit_info or {}
        self.feature_mean = feature_mean

    # ---- scalar mapping
    def rho_from_cov(self, cov: np.ndarray, coef: Optional[np.ndarray] = None) -> np.ndarray:
        c = self.coef if coef is None else coef
        z = c[0] + np.asarray(cov, np.float64) @ c[1:]
        return self.cfg.rho_max * _sigmoid(z)

    def is_near_duplicate(self, cov: np.ndarray, missing: Sequence[str] = ()) -> bool:
        """Same sequence, same frame index, (same camera when cameras are known) and near-identical features: one view observed twice."""
        c = self.cfg
        if not c.near_duplicate_override or cov[3] != 1.0:
            return False
        cam_ok = ("camera" in missing) or cov[1] >= c.near_duplicate_view
        return bool(cam_ok and cov[0] >= c.near_duplicate_cos and cov[2] >= c.near_duplicate_time)

    def estimate(self, records: Sequence[EvidenceRecord], features: Optional[Sequence[Optional[np.ndarray]]] = None
                 ) -> DependenceEstimate:
        K = len(records)
        rho = np.eye(K)
        lo = np.eye(K)
        hi = np.eye(K)
        lims: set = set()
        n_dup = 0
        if self.status != "FITTED":
            lims.add("coefficients are documented priors, not empirically fitted")
        for i in range(K):
            for j in range(i + 1, K):
                fa = features[i] if features is not None else None
                fb = features[j] if features is not None else None
                cov, miss = pair_covariates(records[i], records[j], fa, fb, self.cfg, self.feature_mean)
                lims.update(f"missing covariate: {m}" for m in miss)
                r = float(self.rho_from_cov(cov))
                if self.boot is not None and len(self.boot):
                    rs = np.array([float(self.rho_from_cov(cov, b)) for b in self.boot])
                    rl, rh = float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))
                else:
                    rl, rh = r, r
                    lims.add("no uncertainty interval available (no bootstrap)")
                if self.is_near_duplicate(cov, miss):
                    r = rl = rh = self.cfg.rho_max
                    n_dup += 1
                for M, v in ((rho, r), (lo, rl), (hi, rh)):
                    M[i, j] = M[j, i] = v
        if n_dup:
            lims.add(f"{n_dup} near-duplicate pair(s) (same frame, same camera, near-identical features) treated as copies: rho = rho_max")
        return DependenceEstimate(rho, lo, hi, self.status, sorted(lims))

    def use_matrix(self, est: DependenceEstimate) -> np.ndarray:
        return est.rho_hi if self.cfg.bound == "upper" else est.rho

    # ---- persistence
    def to_dict(self) -> Dict[str, Any]:
        return {"cfg": self.cfg.to_dict(), "coef": self.coef.tolist(), "status": self.status,
                "boot": None if self.boot is None else np.asarray(self.boot).tolist(), "fit_info": self.fit_info,
                "feature_mean": None if self.feature_mean is None else np.asarray(self.feature_mean).tolist()}

    def save(self, path) -> None:
        atomic_write_text(path, json.dumps(self.to_dict(), sort_keys=True))

    @staticmethod
    def load(path) -> "DependenceModel":
        d = json.loads(Path(path).read_text())
        return DependenceModel(DependenceConfig.from_dict(d["cfg"]), np.array(d["coef"]),
                               None if d["boot"] is None else np.array(d["boot"]), d["status"], d["fit_info"],
                               None if d.get("feature_mean") is None else np.array(d["feature_mean"]))


class IndependentDependence(DependenceModel):
    """Ablation arm: observations are ASSUMED independent (rho = 0 off the diagonal).  Exact duplicates are still merged by the integrator
    before dependence is consulted, so this arm isolates what the dependence model adds beyond exact de-duplication.  Never a default."""

    def __init__(self, cfg: DependenceConfig = DependenceConfig()):
        super().__init__(cfg, None, None, "INDEPENDENT_ASSUMED", {"note": "ablation: rho = 0"}, None)

    def estimate(self, records, features=None) -> DependenceEstimate:
        K = len(records)
        I = np.eye(K)
        return DependenceEstimate(I.copy(), I.copy(), I.copy(), self.status, ["observations assumed independent (ablation arm)"])


# ----------------------------------------------------------------------------- fitting
def residual_correlation_targets(scores: np.ndarray, labels: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Empirical pairwise residual correlation used as the fitting target.

    scores: (N,C) centred log-scores of held-out development observations; labels: (N,) ints;
    pairs: (P,2) index pairs.  residual_i = s_i - mean_{class(y_i)}(s); target = max(0, cosine(r_i, r_j)).
    Shared residual structure (same errors made on both views) is exactly what makes two observations
    redundant evidence.
    """
    s = np.asarray(scores, np.float64)
    s = s - s.mean(1, keepdims=True)
    y = np.asarray(labels)
    mu = np.zeros((int(y.max()) + 1, s.shape[1]))
    for c in np.unique(y):
        mu[c] = s[y == c].mean(0)
    r = s - mu[y]
    a, b = r[pairs[:, 0]], r[pairs[:, 1]]
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), 0.0)
    return np.clip(cos, 0.0, 1.0)


def fit_dependence(cov: np.ndarray, target: np.ndarray, cfg: DependenceConfig = DependenceConfig(),
                   n_boot: int = 200, seed: int = 0, l2: float = 1e-2, partition_id: str = "unspecified",
                   feature_mean: Optional[np.ndarray] = None, monotone: bool = False) -> DependenceModel:
    """Fit rho = rho_max * sigmoid(b + w.cov) to soft targets by regularised cross-entropy, with a
    non-parametric bootstrap over pairs for coefficient/rho intervals.

    ``monotone=True`` constrains every covariate coefficient to be >= 0 (the structural prior "more similar => not less dependent"), so a
    fitted model can never rate a near-copy as LESS dependent than a dissimilar pair; the bias stays free."""
    from scipy.optimize import minimize

    X = np.asarray(cov, np.float64)
    t = np.clip(np.asarray(target, np.float64) / cfg.rho_max, 1e-4, 1 - 1e-4)
    assert X.ndim == 2 and X.shape[1] == N_COV and len(X) == len(t) and len(t) >= 10

    def fit_one(Xs, ts):
        A = np.hstack([np.ones((len(Xs), 1)), Xs])

        def f(w):
            z = A @ w
            p = _sigmoid(z)
            loss = -(ts * np.log(p + 1e-12) + (1 - ts) * np.log(1 - p + 1e-12)).mean() + l2 * (w[1:] ** 2).sum()
            g = A.T @ (p - ts) / len(ts)
            g[1:] += 2 * l2 * w[1:]
            return loss, g
        w0 = HEURISTIC_COEF.copy()
        bounds = [(None, None)] + [(0.0, None)] * N_COV if monotone else None
        return minimize(f, w0, jac=True, method="L-BFGS-B", bounds=bounds).x

    coef = fit_one(X, t)
    rng = np.random.default_rng(derive_seed("dep-boot", seed))
    boot = np.stack([fit_one(X[idx], t[idx]) for idx in (rng.integers(0, len(t), len(t)) for _ in range(n_boot))]) \
        if n_boot > 0 else None
    pred = cfg.rho_max * _sigmoid(np.hstack([np.ones((len(X), 1)), X]) @ coef)
    info = {"partition_id": partition_id, "n_pairs": int(len(t)), "n_boot": int(n_boot), "l2": l2, "monotone": bool(monotone),
            "rmse_vs_target": float(np.sqrt(np.mean((pred - target) ** 2)))}
    return DependenceModel(cfg, coef, boot, "FITTED", info, feature_mean)
