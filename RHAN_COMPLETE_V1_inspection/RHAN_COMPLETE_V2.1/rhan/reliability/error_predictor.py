"""Learned error predictor: P(prediction is correct | uncertainty descriptors, quality, visibility, shift score).

A small L2-regularised logistic model (full-batch L-BFGS, deterministic).  It must be trained on data disjoint from
the classifier's training rows (the caller passes DEV/CALIB-role rows); its output is an UNVALIDATED
``p_correct`` until a certificate for ``kind='error_predictor'`` passes on a further held-out split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from ..core.errors import LeakageError
from ..core.hashing import sha256_obj
from ..core.provenance import SplitRole

FEATURES = ("max_prob", "margin", "neg_entropy", "epistemic", "ood", "quality", "visibility")


def descriptor_matrix(probs: np.ndarray, epistemic: Optional[np.ndarray] = None, ood: Optional[np.ndarray] = None,
                      quality: Optional[np.ndarray] = None, visibility: Optional[np.ndarray] = None) -> np.ndarray:
    n = len(probs)
    s = np.sort(probs, 1)
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(1)
    z = lambda v: np.zeros(n) if v is None else np.asarray(v, float)
    return np.stack([s[:, -1], s[:, -1] - s[:, -2], -ent, z(epistemic), z(ood), np.ones(n) if quality is None else z(quality),
                     np.ones(n) if visibility is None else z(visibility)], 1)


@dataclass
class ErrorPredictor:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float
    fit_data_id: str

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = ((np.asarray(X, float) - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def params_hash(self) -> str:
        return sha256_obj({"w": np.round(self.w, 8).tolist(), "b": round(self.b, 8), "mean": np.round(self.mean, 8).tolist(),
                           "std": np.round(self.std, 8).tolist(), "data": self.fit_data_id, "features": FEATURES})[:32]

    def to_dict(self) -> Dict[str, object]:
        return {"mean": np.round(self.mean, 8).tolist(), "std": np.round(self.std, 8).tolist(), "w": np.round(self.w, 8).tolist(),
                "b": round(float(self.b), 8), "fit_data_id": self.fit_data_id, "features": list(FEATURES), "params_hash": self.params_hash()}

    @staticmethod
    def from_dict(d: Dict[str, object]) -> "ErrorPredictor":
        ep = ErrorPredictor(np.asarray(d["mean"], float), np.asarray(d["std"], float), np.asarray(d["w"], float), float(d["b"]), str(d["fit_data_id"]))
        if ep.params_hash() != d["params_hash"]:
            from ..core.errors import IntegrityError
            raise IntegrityError("error predictor parameters do not match their recorded params_hash")
        return ep


def fit_error_predictor(X: np.ndarray, correct: np.ndarray, role: SplitRole, data_id: str, l2: float = 1e-2) -> ErrorPredictor:
    if role not in (SplitRole.DEV, SplitRole.CALIB):
        raise LeakageError(f"error predictor must be fitted on DEV/CALIB rows, not {role.value}")
    X = np.asarray(X, float)
    y = torch.from_numpy(np.asarray(correct, float))
    mean, std = X.mean(0), X.std(0) + 1e-6
    Z = torch.from_numpy((X - mean) / std)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w ** 2).sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    return ErrorPredictor(mean, std, w.detach().numpy(), float(b.detach()), data_id)
