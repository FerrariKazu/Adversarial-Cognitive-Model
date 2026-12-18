"""Redundancy-aware SET-mode evidence integration.

Model (explicit assumptions, none of them claimed as validated):
  * each de-duplicated observation k carries a centred log-score vector s_k (log-softmax of its
    scores minus its mean).  This is a *score*, not a likelihood ratio: the mapping from score to
    evidence is the single gain parameter ``beta`` (fitted on development data, default 1.0 = UNFITTED).
  * the noise of observation k about the common signal has variance v_k = 1/max(q_k, q_min)
    (low image quality -> noisier) and correlation rho_jk with observation j (DependenceModel).
  * the pooled evidence is E = sum_k a_k s_k with LONG-ONLY information weights a >= 0 minimising the pooled variance
    (a = Sigma^{-1} 1 whenever that is already non-negative, otherwise the non-negative least-squares solution of the same
    problem), and the effective evidence count is n_eff = sum_k a_k.  K independent unit-quality observations give
    n_eff = K (naive sum); K perfectly correlated copies give n_eff -> 1.
    Why long-only: the unconstrained BLUE exploits the assumed noise correlations to "cancel" shared noise, which gives
    NEGATIVE weights and n_eff > K for near-singular correlation structures (a chain 1~2~3 with rho = 0.7 gives n_eff = 10 for
    K = 3).  That is an inference about noise structure the data never validated; the constrained rule can only ever
    discount, and with non-negative correlations it guarantees n_eff <= sum_k q_k <= K (Cauchy-Schwarz), i.e. dependence can
    never create evidence.
  * belief = softmax(log_prior + beta * E).

Properties by construction (and enforced by tests/invariants):
  permutation invariance — records are put in a canonical (content-derived) order before any arithmetic
  exact-duplicate invariance — records with equal ``dedup_key`` are merged before integration
  duplicate-inflation resistance — near-copies have rho~1 so they add ~0 to n_eff
  numerical stability — float64, log-sum-exp, PSD projection + ridge, finite-input checks
Set-mode aggregation never depends on acquisition order; acquisition order only affects *which* set exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.config import BaseConfig
from ..core.errors import LeakageError, ProvenanceError, ReliabilityClaimError
from ..core.hashing import sha256_obj
from ..core.provenance import Provenance, ReliabilityStatus
from ..core.types import EvidenceRecord
from .dependence import DependenceModel

RULE_ID = "set-gls/2"   # /2: pooling weights are constrained to be non-negative (see pooling_weights); /1 used unconstrained GLS


@dataclass(frozen=True)
class IntegratorConfig(BaseConfig):
    score_source: str = "normalized"     # "normalized" | "calibrated"
    allow_unvalidated_calibrated: bool = False
    beta: float = 1.0                    # evidence gain (documented default; fit on dev -> status FITTED)
    beta_status: str = "UNFITTED_DEFAULT"
    q_min: float = 0.05                  # quality floor inside the variance model
    exclude_below_quality: float = 0.0    # hard exclusion ("unreliable evidence") threshold
    ridge: float = 1e-6
    clip_negative_weights: bool = True     # True = long-only information weights (the rule); False = unconstrained GLS ablation
    allowed_provenance: Tuple[str, ...] = ("OBSERVED",)
    allow_oracle_masks: bool = False       # oracle-ablation runs only; never in production configs

    def validate(self) -> None:
        assert self.score_source in ("normalized", "calibrated")
        assert self.beta > 0 and 0 < self.q_min <= 1 and self.ridge > 0


@dataclass
class SetIntegration:
    belief: np.ndarray                 # (C,)
    pooled_evidence: np.ndarray        # (C,) E
    n_eff: float
    n_input: int
    n_unique: int
    evidence_ids: List[str]            # canonical order, representatives only
    weights: np.ndarray                # a_k (information weights, sum = n_eff when not clipped)
    scores: np.ndarray                 # (K,C) centred log-scores in canonical order
    quality: np.ndarray
    rho: np.ndarray
    merged_duplicates: Dict[str, List[str]]   # representative evidence_id -> merged evidence_ids
    duplicate_conflicts: List[str]
    excluded: List[str]
    dependence_status: str
    dependence_limitations: List[str]
    rule_id: str
    config_hash: str
    belief_hash: str
    reliability: ReliabilityStatus = ReliabilityStatus.UNVALIDATED
    status_reasons: List[str] = field(default_factory=list)
    weights_constrained: bool = False      # True when the unconstrained BLUE had negative weights and the long-only solution was used


def _log_softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    return z - np.log(np.exp(z).sum())


def centred_log_score(rec: EvidenceRecord, cfg: IntegratorConfig, registry=None) -> np.ndarray:
    sc = rec.scores
    if cfg.score_source == "calibrated":
        if sc.calibrated is None:
            raise ReliabilityClaimError("score_source='calibrated' but a record has no calibrated probabilities")
        if not sc.is_calibrated and not cfg.allow_unvalidated_calibrated:
            raise ReliabilityClaimError("calibrated scores are not backed by a passed certificate "
                                        "(set allow_unvalidated_calibrated=True to use them as UNVALIDATED scores)")
        if sc.is_calibrated and registry is not None and not registry.verify_calibration_info(sc.calibration, sc.model_id, sc.label_space_id):
            raise ReliabilityClaimError("a VALIDATED calibration claim is not backed by a certificate in the supplied registry "
                                        "(forged or stale claim)")
        ls = np.log(np.clip(sc.calibrated, 1e-12, 1.0))
    else:
        ls = _log_softmax(sc.logits)
    return ls - ls.mean()


def nearest_psd_corr(rho: np.ndarray, ridge: float) -> np.ndarray:
    r = 0.5 * (rho + rho.T)
    w, V = np.linalg.eigh(r)
    w = np.clip(w, ridge, None)
    r = (V * w) @ V.T
    d = np.sqrt(np.diag(r))
    r = r / np.outer(d, d)
    np.fill_diagonal(r, 1.0)
    return r


def repair_correlation(rho: np.ndarray, ridge: float) -> np.ndarray:
    """A valid (symmetric, unit-diagonal, entrywise non-negative, PD) correlation matrix close to ``rho``.

    1. nearest PSD matrix by eigenvalue clipping; 2. entrywise clamp to [0, 1] (negative noise correlation is not modelled: dependence may only
    discount evidence); 3. clamping can re-introduce a tiny negative eigenvalue, which the minimal shrinkage toward I that restores
    min-eig >= ridge removes (shrinkage keeps the unit diagonal and the non-negativity)."""
    K = rho.shape[0]
    r = nearest_psd_corr(rho, ridge)
    r = np.clip(r, 0.0, 1.0)
    np.fill_diagonal(r, 1.0)
    e = float(np.linalg.eigvalsh(r).min()) if K else 1.0
    if e < ridge:
        lam = min(1.0, (ridge - e) / (1.0 - e))
        r = (1.0 - lam) * r + lam * np.eye(K)
    return r


def pooling_weights(Sigma: np.ndarray, long_only: bool = True) -> Tuple[np.ndarray, bool, bool]:
    """Information weights ``a`` (sum = n_eff) for the covariance ``Sigma`` -> (a, constrained, fell_back).

    long_only=False : unconstrained BLUE a = Sigma^{-1} 1 (kept as an explicit ablation; can inflate n_eff).
    long_only=True  : argmin_{u >= 0} 1/2 u'Sigma u - 1'u, solved exactly as an NNLS problem on the Cholesky factor (Sigma = L L'):
                      min ||L'u - L^{-1} 1||^2 over u >= 0.  Its KKT conditions are those of the long-only minimum-variance problem
                      with u = w / (w' Sigma w), so n_eff = sum(u) = 1 / (w' Sigma w).  Equal to the BLUE when that is already >= 0."""
    K = Sigma.shape[0]
    ones = np.ones(K)
    a = np.linalg.solve(Sigma, ones)
    if not long_only or bool(np.all(a >= 0)):
        return a, False, False
    from scipy.optimize import nnls
    try:
        L = np.linalg.cholesky(Sigma)
        u, _ = nnls(L.T, np.linalg.solve(L, ones), maxiter=50 * K)
        if np.all(np.isfinite(u)) and u.sum() > 0:
            return u, True, False
    except (np.linalg.LinAlgError, RuntimeError):
        pass
    w = ones / K                                           # fallback: equal weights, n_eff = 1 / (w' Sigma w) (never above K for rho >= 0)
    return w / float(w @ Sigma @ w), True, True


def integrate_set(records: Sequence[EvidenceRecord], dependence: DependenceModel, cfg: IntegratorConfig,
                  n_classes: Optional[int] = None, log_prior: Optional[np.ndarray] = None,
                  features: Optional[Dict[str, np.ndarray]] = None, status_override: Optional[ReliabilityStatus] = None,
                  registry=None) -> SetIntegration:
    allowed = {Provenance(p) for p in cfg.allowed_provenance}
    canon = []
    for r in records:
        if r.provenance not in allowed:
            raise ProvenanceError(f"integrator accepts {sorted(a.value for a in allowed)} only; got {r.provenance.value}")
        c = r.canonical()
        if not cfg.allow_oracle_masks and c.meta.extra.get("mask_source") == "GROUND_TRUTH_ORACLE":
            raise LeakageError("integrator refuses evidence derived from ground-truth oracle masks (oracle ablation only)")
        if not np.all(np.isfinite(c.scores.logits)):
            raise ValueError("non-finite logits in evidence record")
        canon.append(c)
    C = n_classes if n_classes is not None else (canon[0].scores.n_classes if canon else 0)
    if C == 0:
        raise ValueError("n_classes unknown and no records")
    if log_prior is None:
        log_prior = np.full(C, -np.log(C))
    # ---- exact-duplicate merge (deterministic representative = smallest evidence_id)
    groups: Dict[str, List[EvidenceRecord]] = {}
    for c in canon:
        groups.setdefault(c.dedup_key, []).append(c)
    reps: List[Tuple[str, EvidenceRecord, List[str], bool]] = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r.evidence_id)
        conflict = any(not np.array_equal(g[0].scores.logits, x.scores.logits) for x in g[1:])
        reps.append((key, g[0], [x.evidence_id for x in g], conflict))
    conflicts = [rep.evidence_id for _, rep, _, cf in reps if cf]
    # ---- exclusion of unreliable evidence (explicit, reported)
    kept = [(k, r, ids) for k, r, ids, _ in reps if r.quality.quality >= cfg.exclude_below_quality]
    excluded = [r.evidence_id for k, r, ids, _ in reps if r.quality.quality < cfg.exclude_below_quality]
    K = len(kept)
    merged = {r.evidence_id: ids for k, r, ids in kept if len(ids) > 1}
    if K == 0:
        belief = np.exp(_log_softmax(log_prior))
        return SetIntegration(belief, np.zeros(C), 0.0, len(canon), 0, [], np.zeros(0), np.zeros((0, C)), np.zeros(0),
                              np.zeros((0, 0)), merged, conflicts, excluded, dependence.status, [], RULE_ID,
                              cfg.identity_hash(), sha256_obj(belief), ReliabilityStatus.UNVALIDATED,
                              ["no usable evidence"])
    recs = [r for _, r, _ in kept]
    S = np.stack([centred_log_score(r, cfg, registry) for r in recs])                    # (K,C)
    q = np.array([max(r.quality.quality, cfg.q_min) for r in recs])
    v = 1.0 / q
    feats = None
    if features is not None:
        feats = [features.get(r.evidence_id) for r in recs]
    est = dependence.estimate(recs, feats)
    rho = repair_correlation(dependence.use_matrix(est), cfg.ridge)
    sd = np.sqrt(v)
    Sigma = rho * np.outer(sd, sd) + cfg.ridge * np.diag(v)
    a, constrained, fell_back = pooling_weights(Sigma, cfg.clip_negative_weights)
    n_eff = float(a.sum())
    E = a @ S                                                                  # (C,)
    logit = log_prior + cfg.beta * E
    belief = np.exp(_log_softmax(logit))
    reasons = []
    if not cfg.clip_negative_weights:
        reasons.append("UNCONSTRAINED GLS weights (ablation): n_eff can exceed the number of observations")
    if fell_back:
        reasons.append("pooling weights fell back to equal weighting (non-negative solver did not converge)")
    if cfg.beta_status != "FITTED":
        reasons.append("integration gain beta is an unfitted default")
    if est.status != "FITTED":
        reasons.append("dependence model is heuristic/unfitted")
    if any(r.scores.calibration is None or not r.scores.is_calibrated for r in recs):
        reasons.append("input scores are not backed by a validated calibration certificate")
    rel = ReliabilityStatus.UNVALIDATED if status_override is None else status_override
    return SetIntegration(belief, E, n_eff, len(canon), K, [r.evidence_id for r in recs], a, S, q, rho, merged,
                          conflicts, excluded, est.status, est.limitations, RULE_ID, cfg.identity_hash(),
                          sha256_obj(belief), rel, reasons, bool(constrained))


# ----------------------------------------------------------------------------- conventional baselines (G4)
def baseline_belief(name: str, records: Sequence[EvidenceRecord], n_classes: int,
                    cfg: IntegratorConfig = IntegratorConfig(), registry=None) -> np.ndarray:
    """Conventional aggregators evaluated against the redundancy-aware integrator."""
    recs = [r.canonical() for r in records]
    if not recs:
        return np.full(n_classes, 1.0 / n_classes)
    S = np.stack([centred_log_score(r, cfg, registry) for r in recs])
    if name == "naive_sum":            # independent-evidence product of experts (inflates under duplicates)
        z = S.sum(0)
    elif name == "mean_logit":
        z = S.mean(0)
    elif name == "dedup_naive_sum":    # exact-duplicate removal only
        seen, keep = set(), []
        for r, s in zip(recs, S):
            if r.dedup_key not in seen:
                seen.add(r.dedup_key)
                keep.append(s)
        z = np.sum(keep, 0)
    elif name == "max_confidence":
        i = int(np.argmax([r.scores.normalized().max() for r in recs]))
        z = S[i]
    elif name == "prob_average":
        p = np.mean([r.scores.normalized() for r in recs], axis=0)
        return p / p.sum()
    else:
        raise KeyError(name)
    return np.exp(_log_softmax(z))


BASELINES = ("naive_sum", "mean_logit", "dedup_naive_sum", "max_confidence", "prob_average")
