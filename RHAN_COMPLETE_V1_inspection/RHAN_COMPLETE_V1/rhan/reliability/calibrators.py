"""Post-hoc calibrators: temperature scaling and vector scaling.

Rules enforced in code:
* a calibrator may be fitted ONLY on data tagged ``SplitRole.CALIB`` (never train/dev/test);
* fitting returns an UNVALIDATED calibrator — only ``certificate.certify`` on a different split can validate it;
* ``params_hash`` identifies the exact parameters, so a certificate cannot be re-used for a re-fitted calibrator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from ..core.errors import ConfigError, IntegrityError, LeakageError
from ..core.hashing import sha256_obj
from ..core.provenance import SplitRole
from .metrics import softmax


@dataclass(frozen=True)
class CalibrationData:
    logits: np.ndarray
    y: np.ndarray
    role: SplitRole
    data_id: str                      # hash of the partition/rows this came from (for certificate provenance)
    clusters: Optional[Sequence] = None

    def require_role(self, role: SplitRole) -> None:
        if self.role != role:
            raise LeakageError(f"calibrator fitting requires {role.value} data, got {self.role.value}")


class Calibrator:
    method = "identity"

    def apply(self, logits: np.ndarray) -> np.ndarray:         # -> probabilities
        return softmax(logits)

    def params(self) -> Dict[str, Any]:
        return {}

    def params_hash(self) -> str:
        return sha256_obj({"method": self.method, "params": self.params(), "fit_data": getattr(self, "fit_data_id", None)})[:32]


class TemperatureScaler(Calibrator):
    method = "temperature"

    def __init__(self, T: float = 1.0, fit_data_id: Optional[str] = None):
        self.T, self.fit_data_id = float(T), fit_data_id

    def fit(self, data: CalibrationData) -> "TemperatureScaler":
        data.require_role(SplitRole.CALIB)
        lg, y = np.asarray(data.logits, np.float64), np.asarray(data.y)

        def nll(logT):
            p = softmax(lg, float(np.exp(logT)))
            return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())

        r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(50.0)), method="bounded", options={"xatol": 1e-8})
        self.T, self.fit_data_id = float(np.exp(r.x)), data.data_id
        return self

    def apply(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits, self.T)

    def params(self) -> Dict[str, Any]:
        return {"T": round(self.T, 8)}


class VectorScaler(Calibrator):
    """Per-class scale and bias, L2-regularised towards the identity map (scale 1, bias 0)."""

    method = "vector"

    def __init__(self, w: Optional[np.ndarray] = None, b: Optional[np.ndarray] = None, l2: float = 1e-2, fit_data_id: Optional[str] = None):
        self.w, self.b, self.l2, self.fit_data_id = w, b, l2, fit_data_id

    def fit(self, data: CalibrationData) -> "VectorScaler":
        data.require_role(SplitRole.CALIB)
        X = torch.from_numpy(np.asarray(data.logits, np.float64))
        y = torch.from_numpy(np.asarray(data.y, np.int64))
        C = X.shape[1]
        w = torch.ones(C, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(C, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(X * w + b, y) + self.l2 * (((w - 1) ** 2).sum() + (b ** 2).sum()) / 2
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b, self.fit_data_id = w.detach().numpy(), b.detach().numpy(), data.data_id
        return self

    def apply(self, logits: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("VectorScaler not fitted")
        return softmax(np.asarray(logits, np.float64) * self.w + self.b)

    def params(self) -> Dict[str, Any]:
        return {"w": np.round(self.w, 8).tolist(), "b": np.round(self.b, 8).tolist()}


def calibrator_to_dict(c: Calibrator) -> Dict[str, Any]:
    """Serialisable form of a fitted calibrator (parameters + the hash a certificate binds to)."""
    return {"method": c.method, "params": c.params(), "fit_data_id": getattr(c, "fit_data_id", None), "params_hash": c.params_hash()}


def calibrator_from_dict(d: Dict[str, Any]) -> Calibrator:
    """Rebuild a calibrator and verify that its parameters still hash to the recorded ``params_hash`` (a certificate would otherwise not apply)."""
    m, prm, fid = d["method"], d.get("params", {}), d.get("fit_data_id")
    if m == "temperature":
        c: Calibrator = TemperatureScaler(prm["T"], fid)
    elif m == "vector":
        c = VectorScaler(np.asarray(prm["w"], np.float64), np.asarray(prm["b"], np.float64), fit_data_id=fid)
    elif m == "identity":
        c = Calibrator()
    else:
        raise ConfigError(f"unknown calibrator method {m!r}")
    if c.params_hash() != d["params_hash"]:
        raise IntegrityError("calibrator parameters do not match their recorded params_hash")
    return c
