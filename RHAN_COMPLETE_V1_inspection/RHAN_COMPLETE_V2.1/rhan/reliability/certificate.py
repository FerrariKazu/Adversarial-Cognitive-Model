"""Reliability certificates: the ONLY route to ReliabilityStatus.VALIDATED.

Flow (each step enforced in code):
 1. criteria are written down as data (``CertificateCriteria``) and FROZEN in the registry (timestamped hash);
 2. a calibrator / error predictor is fitted on CALIB rows;
 3. metrics are computed on a different split (DEV or TEST) with sequence-cluster CIs;
 4. ``certify`` evaluates the frozen criteria against the CI bound that is conservative for each criterion;
 5. the registry binds the certificate to (kind, model_id, label_space_id, params_hash);
 6. only ``registry.attach_*`` produce VALIDATED claims, and only when the registry accepts the certificate's scope.

Scopes: ``final-test`` = TEST split + criteria derived on DEV (or preregistered) -> counts in production registries;
``development`` = anything else -> counts only if the registry was opened with ``accept_development=True``.
A passed certificate is valid for the same model, label space and — by assumption, not by proof — the same data
domain as its validation split; it says nothing about shifted data (the shift indicator is separate).
Integrity of the registry file is checked by hash (accidental corruption); it is not authenticated.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import GateError, IntegrityError, LeakageError
from ..core.hashing import atomic_write_text, canonical_json, sha256_obj
from ..core.provenance import ReliabilityStatus, SplitRole
from ..core.types import CalibrationInfo, ScoreSet
from ..evaluation.stats import CI
from .calibrators import Calibrator

KINDS = ("calibration", "error_predictor", "selective", "quality")


@dataclass(frozen=True)
class Criterion:
    metric: str
    op: str                      # "<=" (smaller is better, test the CI upper bound) | ">=" (test the CI lower bound)
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return {"metric": self.metric, "op": self.op, "threshold": self.threshold}


@dataclass(frozen=True)
class CertificateCriteria:
    name: str
    kind: str
    criteria: Tuple[Criterion, ...]
    min_samples: int
    min_clusters: int
    derivation: str              # "dev-derived:<id>" | "preregistered:<id>" | "documented-default-UNDERIVED"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown certificate kind {self.kind!r}")
        for c in self.criteria:
            if c.op not in ("<=", ">="):
                raise ValueError(f"bad op {c.op!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "criteria": [c.to_dict() for c in self.criteria],
                "min_samples": self.min_samples, "min_clusters": self.min_clusters, "derivation": self.derivation}

    def hash(self) -> str:
        return sha256_obj(self.to_dict())[:32]

    @property
    def is_derived(self) -> bool:
        return self.derivation.startswith(("dev-derived:", "preregistered:"))


def default_calibration_criteria(max_ece: float = 0.05) -> CertificateCriteria:
    """Documented-default criteria for SMOKE/DEVELOPMENT use only: the numbers are not derived from data (derivation says so)."""
    return CertificateCriteria("calibration-default", "calibration",
                               (Criterion("ece", "<=", max_ece), Criterion("nll_minus_raw_nll", "<=", 0.0)),
                               min_samples=200, min_clusters=20, derivation="documented-default-UNDERIVED")


@dataclass(frozen=True)
class Certificate:
    kind: str
    model_id: str
    label_space_id: str
    params_hash: str
    criteria: Dict[str, Any]
    criteria_hash: str
    criteria_derivation: str
    validation_role: str
    validation_data_id: str
    fit_data_id: Optional[str]
    n_samples: int
    n_clusters: int
    metrics: Dict[str, Dict[str, float]]
    results: Tuple[Dict[str, Any], ...]
    passed: bool
    scope: str                    # final-test | development
    evaluated_at: str
    limitations: Tuple[str, ...] = (
        "valid only for this model, label space and the data domain of the validation split (by assumption)",
        "says nothing about distribution shift",
        "confidence intervals resample whole sequences; sequence-disjoint is not physical-instance-disjoint",
    )

    def body(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @property
    def certificate_id(self) -> str:
        return sha256_obj(self.body())[:32]

    def to_dict(self) -> Dict[str, Any]:
        d = self.body()
        d["results"] = list(d["results"])
        d["limitations"] = list(d["limitations"])
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Certificate":
        d = dict(d)
        d["results"] = tuple(d["results"])
        d["limitations"] = tuple(d["limitations"])
        return Certificate(**d)


def certify(criteria: CertificateCriteria, registry: "ReliabilityRegistry", *, model_id: str, label_space_id: str, params_hash: str,
            metrics: Mapping[str, CI], n_samples: int, n_clusters: int, validation_role: SplitRole, validation_data_id: str,
            fit_data_id: Optional[str] = None) -> Certificate:
    """Evaluate FROZEN criteria on held-out metrics. Raises if the protocol was not followed; returns passed True/False otherwise."""
    if validation_role not in (SplitRole.DEV, SplitRole.TEST):
        raise LeakageError(f"certificates are evaluated on DEV or TEST rows, not {validation_role.value}")
    if fit_data_id is not None and fit_data_id == validation_data_id:
        raise LeakageError("validation data must differ from the data the estimator was fitted on")
    if not registry.is_frozen(criteria):
        raise GateError("criteria were not frozen in the registry before evaluation (call registry.freeze(criteria) first)")
    results, ok = [], True
    for c in criteria.criteria:
        ci = metrics.get(c.metric)
        if ci is None:
            results.append({**c.to_dict(), "observed": None, "passed": False, "reason": "metric missing"})
            ok = False
            continue
        bound = ci.hi if c.op == "<=" else ci.lo
        p = bool(bound <= c.threshold) if c.op == "<=" else bool(bound >= c.threshold)
        results.append({**c.to_dict(), "tested_bound": float(bound), "estimate": float(ci.estimate), "passed": p})
        ok = ok and p
    if n_samples < criteria.min_samples:
        results.append({"metric": "n_samples", "op": ">=", "threshold": criteria.min_samples, "observed": n_samples, "passed": False})
        ok = False
    if n_clusters < criteria.min_clusters:
        results.append({"metric": "n_clusters", "op": ">=", "threshold": criteria.min_clusters, "observed": n_clusters, "passed": False})
        ok = False
    scope = "final-test" if (validation_role == SplitRole.TEST and criteria.is_derived) else "development"
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    cert = Certificate(criteria.kind, model_id, label_space_id, params_hash, criteria.to_dict(), criteria.hash(), criteria.derivation,
                       validation_role.value, validation_data_id, fit_data_id, int(n_samples), int(n_clusters),
                       {k: v.to_dict() for k, v in metrics.items()}, tuple(results), bool(ok), scope, now)
    registry.register(cert)
    return cert


class ReliabilityRegistry:
    """Holds frozen criteria and certificates; resolves what ReliabilityStatus a (model, estimator) pair has earned."""

    def __init__(self, path: Optional[str | Path] = None, accept_development: bool = False):
        self.path = Path(path) if path else None
        self.accept_development = accept_development
        self._frozen: Dict[str, Dict[str, Any]] = {}
        self._certs: Dict[str, Dict[str, Any]] = {}
        if self.path and self.path.exists():
            self._load()

    # ---- persistence (hash-checked against accidental corruption)
    def _load(self) -> None:
        d = json.loads(self.path.read_text(encoding="utf-8"))
        self._frozen, self._certs = d["frozen"], d["certs"]
        for cid, c in self._certs.items():
            if Certificate.from_dict(c).certificate_id != cid:
                raise IntegrityError(f"certificate {cid} does not match its content hash")

    def _save(self) -> None:
        if self.path:
            atomic_write_text(self.path, canonical_json({"frozen": self._frozen, "certs": self._certs}))

    def freeze(self, criteria: CertificateCriteria) -> str:
        h = criteria.hash()
        if h not in self._frozen:
            self._frozen[h] = {"criteria": criteria.to_dict(), "frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
            self._save()
        return h

    def is_frozen(self, criteria: CertificateCriteria) -> bool:
        return criteria.hash() in self._frozen

    def register(self, cert: Certificate) -> str:
        self._certs[cert.certificate_id] = cert.to_dict()
        self._save()
        return cert.certificate_id

    def get(self, certificate_id: str) -> Certificate:
        c = Certificate.from_dict(self._certs[certificate_id])
        if c.certificate_id != certificate_id:
            raise IntegrityError(f"certificate {certificate_id} content changed")
        return c

    def certificates(self) -> Sequence[Certificate]:
        return [Certificate.from_dict(c) for c in self._certs.values()]

    # ---- resolving claims
    def _accepts(self, c: Certificate) -> bool:
        if not c.passed:
            return False
        if c.scope == "final-test":
            return True
        return self.accept_development

    def status_for(self, kind: str, model_id: str, label_space_id: str, params_hash: str) -> Tuple[ReliabilityStatus, Optional[str]]:
        best: Optional[Certificate] = None
        for c in self.certificates():
            if (c.kind, c.model_id, c.label_space_id, c.params_hash) == (kind, model_id, label_space_id, params_hash) and self._accepts(c):
                if best is None or c.evaluated_at >= best.evaluated_at:
                    best = c
        return (ReliabilityStatus.VALIDATED, best.certificate_id) if best else (ReliabilityStatus.UNVALIDATED, None)

    def verify_calibration_info(self, info: CalibrationInfo, model_id: str, label_space_id: str) -> bool:
        """True iff a VALIDATED claim is backed by a certificate this registry accepts for exactly these parameters."""
        if info.status != ReliabilityStatus.VALIDATED:
            return False
        if not info.certificate_id or info.certificate_id not in self._certs:
            return False
        c = self.get(info.certificate_id)
        return (self._accepts(c) and c.kind == "calibration" and c.model_id == model_id and c.label_space_id == label_space_id
                and c.params_hash == info.params_hash)

    # ---- the only constructors of validated claims
    def attach_calibration(self, logits: np.ndarray, calibrator: Calibrator, model_id: str, label_space_id: str) -> ScoreSet:
        status, cid = self.status_for("calibration", model_id, label_space_id, calibrator.params_hash())
        info = CalibrationInfo(calibrator.method, calibrator.params_hash(), status, cid)
        return ScoreSet(np.asarray(logits, float), label_space_id, model_id, calibrator.apply(np.asarray(logits, float)[None])[0], info)

    def uncertainty_status(self, kind: str, model_id: str, label_space_id: str, params_hash: str) -> Tuple[ReliabilityStatus, Optional[str]]:
        return self.status_for(kind, model_id, label_space_id, params_hash)
