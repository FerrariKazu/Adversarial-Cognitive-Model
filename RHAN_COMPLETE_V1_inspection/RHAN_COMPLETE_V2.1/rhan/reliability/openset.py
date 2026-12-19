"""Open-set ("unseen part") rejection.  D-060.

Why this exists: on the v4 run about 75% of images from categories held out of every split were still ACCEPTED.  For an inspection system, a part it has never
seen being accepted as a known class is the worst failure it can have.  The existing shift detector (Mahalanobis) was only shown to work on SIMULATED noise.

What this module does: scores how *unfamiliar* an observation is (higher = more unfamiliar) with four scorers, puts every score on one scale: ``(raw - median) / (q95 - median)`` of the
known CALIB rows (0 = a typical known row, 1 = the edge of the known range, 3 = three known-ranges out).  A rank/percentile scale was tried first and saturates: a
novel row beyond every known row is "percentile 1.0" however far out it is, which makes a threshold meaningless.  Observations above a threshold are UNFAMILIAR.

Scorers
    maha       min-class Mahalanobis distance in feature space (the S3 detector family)       fitted on TRAIN features
    knn        mean cosine distance to the k nearest TRAIN rows (a non-parametric view)        reference = TRAIN rows
    max_logit  minus the largest raw logit                                                     uses the trained head, no fitting
    energy     minus logsumexp of the raw logits                                               uses the trained head, no fitting

Threshold selection (the part that must not see the evaluation novelty):
    * the FEATURE-space rule ("combined" = mean percentile of maha and knn) gets its threshold by LEAVE-CLASS-OUT pseudo-novelty: in each fold a few known classes are
      held out, both scorers are re-fitted without them, and the held-out classes play the unfamiliar part.  The threshold is the (fold-median) normalised score at which
      ``target_novel_accept`` of the pseudo-novel rows would still pass.  Evaluation novel categories are never used.
    * the logit-based scorers cannot be treated this way (the head has already been trained on every known class, so held-out classes are not novel to it); their
      threshold is a known-CALIB quantile (``1 - known_false_flag``): it fixes the false-alarm rate on known parts and says nothing about novelty.
Assumption stated plainly: leave-class-out pseudo-novelty is a *proxy*.  It transfers to real novel parts only to the extent that unseen classes within the known
family resemble unseen parts outside it.  It carries no coverage guarantee for real novelty; the S10 evaluation measures what happens.

An ``OpenSetVerdict`` is derived, INFERRED information.  It is never evidence: it cannot be turned into an evidence record and never enters the ledger.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import LeakageError, ProvenanceError
from ..core.provenance import SplitRole
from ..core.seed import derive_seed
from .shift import ShiftDetector, fit_shift_detector

SCORERS = ("maha", "knn", "max_logit", "energy")
FEATURE_SCORERS = ("maha", "knn")
REASON = "unfamiliar_part"


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _knn_distance(q: np.ndarray, ref_unit: np.ndarray, k: int, chunk: int = 512) -> np.ndarray:
    qu = _unit(q)
    out = np.empty(len(qu))
    kk = min(k, len(ref_unit))
    for s in range(0, len(qu), chunk):
        sim = qu[s:s + chunk] @ ref_unit.T
        top = np.partition(sim, -kk, axis=1)[:, -kk:]
        out[s:s + chunk] = 1.0 - top.mean(1)
    return out


def _logsumexp(a: np.ndarray) -> np.ndarray:
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0]


@dataclass
class OpenSetModel:
    """Fitted scorers plus the known-CALIB score distribution each percentile is read against."""
    shift: Optional[ShiftDetector]
    ref_unit: Optional[np.ndarray]
    k: int
    cdf: Dict[str, np.ndarray]                       # sorted known-CALIB raw scores per scorer (for percentile REPORTING only)
    scorers: Tuple[str, ...] = SCORERS

    def raw(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for nm in self.scorers:
            if nm == "maha":
                out[nm] = self.shift.score(X)
            elif nm == "knn":
                out[nm] = _knn_distance(X, self.ref_unit, self.k)
            elif nm == "max_logit":
                out[nm] = -np.asarray(logits, np.float64).max(1)
            elif nm == "energy":
                out[nm] = -_logsumexp(np.asarray(logits, np.float64))
        return out

    def normalised(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """(raw - median) / (q95 - median) of the known CALIB scores: 0 typical, 1 at the edge of the known range, unbounded above (no saturation)."""
        out = {}
        for nm, v in self.raw(X, logits).items():
            med, q95 = np.quantile(self.cdf[nm], 0.5), np.quantile(self.cdf[nm], 0.95)
            out[nm] = (v - med) / max(q95 - med, 1e-12)
        return out

    def percentiles(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """Fraction of known CALIB rows whose score is <= this row's score (1.0 = more unfamiliar than every known row)."""
        r = self.raw(X, logits)
        return {nm: np.searchsorted(self.cdf[nm], v, side="right") / len(self.cdf[nm]) for nm, v in r.items()}

    def combined(self, X: np.ndarray, logits: Optional[np.ndarray] = None, names: Sequence[str] = FEATURE_SCORERS) -> np.ndarray:
        p = self.normalised(X, logits)
        return np.mean([p[n] for n in names], axis=0)


def fit_openset_model(X_train: np.ndarray, y_train: np.ndarray, train_role: SplitRole, X_calib: np.ndarray, logits_calib: Optional[np.ndarray],
                      calib_role: SplitRole, *, scorers: Sequence[str] = SCORERS, k: int = 5, ref_max: int = 20000, seed: int = 0) -> OpenSetModel:
    """Scorers are fitted on TRAIN rows; the percentile reference is known CALIB rows.  Anything else raises LeakageError (the evaluation partitions stay unseen)."""
    if train_role != SplitRole.TRAIN or calib_role != SplitRole.CALIB:
        raise LeakageError("open-set scorers are fitted on TRAIN rows and referenced on CALIB rows only")
    unknown = set(scorers) - set(SCORERS)
    if unknown:
        raise ValueError(f"unknown scorers {sorted(unknown)}")
    shift = fit_shift_detector(X_train, y_train, SplitRole.TRAIN) if "maha" in scorers else None
    ref = None
    if "knn" in scorers:
        idx = np.arange(len(X_train))
        if len(idx) > ref_max:
            idx = np.sort(np.random.default_rng(derive_seed("openset-ref", seed)).choice(idx, ref_max, replace=False))
        ref = _unit(np.asarray(X_train)[idx])
    m = OpenSetModel(shift, ref, k, {}, tuple(scorers))
    raw = m.raw(X_calib, logits_calib)
    m.cdf = {nm: np.sort(v) for nm, v in raw.items()}
    return m


@dataclass(frozen=True)
class LeaveClassOutResult:
    threshold: float                                    # normalised combined feature score above which a row is flagged UNFAMILIAR
    fold_thresholds: Tuple[float, ...]
    fold_known_false_flag: Tuple[float, ...]            # what that fold's threshold would flag among its own KNOWN calib rows
    fold_pseudo_novel_accepted: Tuple[float, ...]       # share of pseudo-novel rows still passing at the aggregated threshold, per fold
    n_folds: int
    classes_held_out: Tuple[Tuple[int, ...], ...]


def select_threshold_leave_class_out(X_train: np.ndarray, y_train: np.ndarray, X_calib: np.ndarray, y_calib: np.ndarray, *, n_classes: int, target_novel_accept: float,
                                     n_folds: int = 5, holdout_fraction: float = 0.2, k: int = 5, ref_max: int = 20000, seed: int = 0) -> LeaveClassOutResult:
    """Threshold for the feature-space combined score without ever touching evaluation novelty (see the module docstring)."""
    if not (0.0 < target_novel_accept < 1.0):
        raise ValueError("target_novel_accept must be in (0, 1)")
    if n_classes < 3:
        raise ValueError("leave-class-out pseudo-novelty needs at least 3 known classes")
    m_out = int(max(1, min(n_classes - 2, round(holdout_fraction * n_classes))))
    rng = np.random.default_rng(derive_seed("openset-lco", seed))
    qs: List[float] = []
    kf: List[float] = []
    folds: List[Tuple[int, ...]] = []
    novel_sc: List[np.ndarray] = []
    for _ in range(n_folds):
        out = tuple(sorted(int(c) for c in rng.choice(n_classes, m_out, replace=False)))
        keep_mask_tr, keep_mask_ca = ~np.isin(y_train, out), ~np.isin(y_calib, out)
        # re-index the kept classes 0..K'-1 for the class-conditional fit
        kept = [c for c in range(n_classes) if c not in out]
        remap = {c: i for i, c in enumerate(kept)}
        y_tr = np.array([remap[int(c)] for c in y_train[keep_mask_tr]])
        mdl = fit_openset_model(X_train[keep_mask_tr], y_tr, SplitRole.TRAIN, X_calib[keep_mask_ca], None, SplitRole.CALIB, scorers=FEATURE_SCORERS, k=k, ref_max=ref_max, seed=seed)
        pseudo = np.concatenate([X_calib[~keep_mask_ca], X_train[~keep_mask_tr]])        # unseen by THIS fold's fit, whatever the full model saw
        if len(pseudo) == 0:
            continue
        sc_novel = mdl.combined(pseudo, None)
        q = float(np.quantile(sc_novel, target_novel_accept))                              # flagged when combined > q: ~target of the pseudo-novel rows pass
        known_sc = mdl.combined(X_calib[keep_mask_ca], None)
        qs.append(q); kf.append(float((known_sc > q).mean())); folds.append(out); novel_sc.append(sc_novel)
    if not qs:
        raise ValueError("no usable leave-class-out fold (no held-out rows)")
    thr = float(np.median(qs))
    return LeaveClassOutResult(thr, tuple(qs), tuple(kf), tuple(float((s <= thr).mean()) for s in novel_sc), len(qs), tuple(folds))


@dataclass(frozen=True)
class OpenSetVerdict:
    state: str                                      # "KNOWN" | "UNFAMILIAR"
    score: float                                    # combined percentile in [0, 1]
    fired: Tuple[str, ...]                          # scorers above their own thresholds
    reason: str = ""

    @property
    def unfamiliar(self) -> bool:
        return self.state == "UNFAMILIAR"

    def as_evidence_record(self):
        raise ProvenanceError("an open-set verdict is derived information, never evidence")


@dataclass
class OpenSetDetector:
    """A fitted model plus thresholds: per-view verdicts and a sequence-level aggregate."""
    model: OpenSetModel
    combined_threshold: float                       # percentile of the feature-space combined score (leave-class-out)
    logit_threshold: float                          # percentile for max_logit / energy (known-CALIB false-alarm budget: 1 - known_false_flag)
    use: Tuple[str, ...] = ("combined",)            # which rules may flag: any of combined | maha | knn | max_logit | energy
    seq_fraction: float = 0.5                       # a sequence is UNFAMILIAR when at least this share of its views are
    meta: Dict[str, object] = field(default_factory=dict)

    def flags(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        p = self.model.normalised(X, logits)
        out: Dict[str, np.ndarray] = {}
        fs = [n for n in FEATURE_SCORERS if n in p]
        if fs:
            out["combined"] = np.mean([p[n] for n in fs], axis=0) > self.combined_threshold
        for n in SCORERS:
            if n in p:
                out[n] = p[n] > self.logit_threshold
        return out

    def verdicts(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> List[OpenSetVerdict]:
        p = self.model.normalised(X, logits)
        fl = self.flags(X, logits)
        fs = [n for n in FEATURE_SCORERS if n in p]
        score = np.mean([p[n] for n in fs], axis=0) if fs else np.zeros(len(X))
        out = []
        for i in range(len(X)):
            fired = tuple(n for n in self.use if n in fl and bool(fl[n][i]))
            out.append(OpenSetVerdict("UNFAMILIAR" if fired else "KNOWN", float(score[i]), fired, REASON if fired else ""))
        return out

    def sequence_unfamiliar(self, verdicts: Sequence[OpenSetVerdict]) -> bool:
        return bool(verdicts) and (sum(v.unfamiliar for v in verdicts) / len(verdicts)) >= self.seq_fraction

    # -------------------------------------------------------------------------- persistence (plain npz + json: no pickle)
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        arrays = {f"cdf_{k}": v for k, v in self.model.cdf.items()}
        if self.model.shift is not None:
            arrays.update(shift_means=self.model.shift.means, shift_prec=self.model.shift.prec)
        if self.model.ref_unit is not None:
            arrays["ref_unit"] = self.model.ref_unit
        np.savez(d / "openset.npz", **arrays)
        (d / "openset.json").write_text(json.dumps({"scorers": list(self.model.scorers, encoding="utf-8"), "k": self.model.k, "combined_threshold": self.combined_threshold,
                                                    "logit_threshold": self.logit_threshold, "use": list(self.use), "seq_fraction": self.seq_fraction,
                                                    "dim": None if self.model.shift is None else self.model.shift.dim, "meta": self.meta}, sort_keys=True), encoding="utf-8")

    @staticmethod
    def load(directory: str | Path) -> "OpenSetDetector":
        d = Path(directory)
        j = json.loads((d / "openset.json").read_text(encoding="utf-8"))
        z = np.load(d / "openset.npz")
        shift = ShiftDetector(z["shift_means"], z["shift_prec"], int(j["dim"])) if "shift_means" in z.files else None
        mdl = OpenSetModel(shift, z["ref_unit"] if "ref_unit" in z.files else None, int(j["k"]), {n: z[f"cdf_{n}"] for n in j["scorers"]}, tuple(j["scorers"]))
        return OpenSetDetector(mdl, float(j["combined_threshold"]), float(j["logit_threshold"]), tuple(j["use"]), float(j["seq_fraction"]), dict(j.get("meta", {})))


def fit_detector(X_train, y_train, X_calib, y_calib, logits_calib, *, n_classes: int, target_novel_accept: float = 0.2, known_false_flag: float = 0.05,
                 n_folds: int = 5, holdout_fraction: float = 0.2, k: int = 5, ref_max: int = 20000, seed: int = 0, use: Sequence[str] = ("combined",),
                 scorers: Sequence[str] = SCORERS) -> Tuple[OpenSetDetector, LeaveClassOutResult]:
    """End-to-end fit: scorers on TRAIN, percentile reference on CALIB, thresholds as described in the module docstring."""
    mdl = fit_openset_model(X_train, y_train, SplitRole.TRAIN, X_calib, logits_calib, SplitRole.CALIB, scorers=scorers, k=k, ref_max=ref_max, seed=seed)
    lco = select_threshold_leave_class_out(X_train, y_train, X_calib, y_calib, n_classes=n_classes, target_novel_accept=target_novel_accept, n_folds=n_folds,
                                           holdout_fraction=holdout_fraction, k=k, ref_max=ref_max, seed=seed)
    ref_norm = mdl.normalised(X_calib, logits_calib)
    single_thr = float(max(np.quantile(v, 1.0 - known_false_flag) for v in ref_norm.values()))     # one shared single-scorer threshold at the false-alarm budget
    det = OpenSetDetector(mdl, lco.threshold, single_thr, tuple(use),
                          meta={"target_novel_accept": target_novel_accept, "known_false_flag": known_false_flag, "folds": lco.n_folds})
    return det, lco
