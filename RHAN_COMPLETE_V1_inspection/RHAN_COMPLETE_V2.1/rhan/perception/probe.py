"""Deterministic L2-regularised softmax-regression probe (full-batch L-BFGS) and nearest-class-mean baseline.

Used as the W0 linear-probe reference and by representation comparisons.  Standardisation statistics are
fitted on the TRAIN rows only and stored in the probe, so applying it to other splits cannot leak.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class LinearProbe:
    mean: np.ndarray
    std: np.ndarray
    W: np.ndarray        # (D, C)
    b: np.ndarray        # (C,)
    n_classes: int

    def logits(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, np.float64) - self.mean) / self.std
        return z @ self.W + self.b

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.logits(x).argmax(1)


def fit_linear_probe(x: np.ndarray, y: np.ndarray, n_classes: Optional[int] = None, l2: float = 1e-2, max_iter: int = 200,
                     class_balanced: bool = False) -> LinearProbe:
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.int64)
    C = n_classes or int(y.max()) + 1
    mean, std = x.mean(0), x.std(0) + 1e-6
    X = torch.from_numpy((x - mean) / std)
    Y = torch.from_numpy(y)
    W = torch.zeros(x.shape[1], C, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(C, dtype=torch.float64, requires_grad=True)
    if class_balanced:
        cnt = torch.bincount(Y, minlength=C).clamp(min=1).double()
        w = (1.0 / cnt)[Y]
        w = w / w.sum() * len(Y)
    else:
        w = torch.ones(len(Y), dtype=torch.float64)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                            tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        nll = (torch.nn.functional.cross_entropy(X @ W + b, Y, reduction="none") * w).mean()
        loss = nll + l2 * (W ** 2).sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    return LinearProbe(mean, std, W.detach().numpy(), b.detach().numpy(), C)


def nearest_class_mean_logits(x_train: np.ndarray, y_train: np.ndarray, x: np.ndarray, n_classes: int, temp: float = 1.0) -> np.ndarray:
    mu = np.stack([x_train[y_train == c].mean(0) for c in range(n_classes)])
    d = ((x[:, None] - mu[None]) ** 2).sum(-1)
    return -d / temp
