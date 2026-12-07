"""Class-conditional observation model used to PREDICT how informative a candidate view would be.

Why not forecast the candidate's features and score them?  A forecast confident in the wrong direction looks maximally informative
(``rollout.mc_expected_entropy_reduction`` rewards confirmation; D-011), and a planner can learn to exploit that.  Here the expected
posterior is computed from what a view of class y typically yields on TRAIN data, optionally conditioned on a low-dimensional,
auditable signal (the view's visibility).  The world model may supply that one number; it cannot move the scores themselves.

Fitted on TRAIN-role observations only.  UNVALIDATED.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..core.errors import LeakageError
from ..core.hashing import sha256_obj
from ..core.provenance import SplitRole


def centred_log_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, np.float64)
    z = z - z.max(-1, keepdims=True)
    ls = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return ls - ls.mean(-1, keepdims=True)


class ClassConditionalObsModel:
    def __init__(self, n_bins: int = 4):
        self.n_bins = n_bins
        self.edges: Optional[np.ndarray] = None
        self.pool: Dict[int, Dict[int, np.ndarray]] = {}
        self.class_pool: Dict[int, np.ndarray] = {}
        self.n_classes = 0
        self.fit_data_id: Optional[str] = None
        self.n_train = 0

    def fit(self, logits: np.ndarray, labels: np.ndarray, visibility: np.ndarray, role: SplitRole, data_id: str) -> "ClassConditionalObsModel":
        if role != SplitRole.TRAIN:
            raise LeakageError("the observation model is fitted on TRAIN-role observations only")
        L = centred_log_softmax(logits)
        y = np.asarray(labels, np.int64)
        v = np.asarray(visibility, np.float64)
        self.n_classes = L.shape[1]
        self.edges = np.quantile(v, np.linspace(0, 1, self.n_bins + 1)[1:-1]) if self.n_bins > 1 else np.zeros(0)
        b = np.searchsorted(self.edges, v, side="right")
        self.pool, self.class_pool = {}, {}
        for c in range(self.n_classes):
            m = y == c
            if m.sum() == 0:
                raise ValueError(f"class {c} has no TRAIN observation")
            self.class_pool[c] = L[m]
            self.pool[c] = {k: L[m & (b == k)] for k in range(self.n_bins) if (m & (b == k)).sum() >= 3}
        self.fit_data_id, self.n_train = data_id, len(L)
        return self

    def bin_of(self, vis: float) -> int:
        return int(np.searchsorted(self.edges, vis, side="right"))

    def sample(self, classes: np.ndarray, vis: Optional[float], u: np.ndarray) -> np.ndarray:
        """Centred log-scores of one view per entry: classes (n,), u in [0,1) (n,) (common random numbers across candidates)."""
        out = np.empty((len(classes), self.n_classes))
        k = None if vis is None else self.bin_of(float(vis))
        for i, (c, ui) in enumerate(zip(classes, u)):
            pool = self.pool[int(c)].get(k) if k is not None else None
            if pool is None:
                pool = self.class_pool[int(c)]
            out[i] = pool[min(int(ui * len(pool)), len(pool) - 1)]
        return out

    def params_hash(self) -> str:
        return sha256_obj({"edges": None if self.edges is None else self.edges.round(9).tolist(), "n": self.n_train,
                           "sizes": {c: [len(self.class_pool[c])] for c in sorted(self.class_pool)}})[:16]

    # ------------------------------------------------------------------ persistence (the integrated system re-uses the fitted model)
    def save(self, path: str | Path) -> None:
        arrays = {"edges": np.asarray(self.edges if self.edges is not None else [], np.float64)}
        for c, a in self.class_pool.items():
            arrays[f"class_{c}"] = a
        for c, bins in self.pool.items():
            for k, a in bins.items():
                arrays[f"pool_{c}_{k}"] = a
        arrays["meta"] = np.frombuffer(json.dumps({"n_bins": self.n_bins, "n_classes": self.n_classes, "fit_data_id": self.fit_data_id,
                                                   "n_train": self.n_train}, sort_keys=True).encode(), dtype=np.uint8)
        np.savez_compressed(Path(path), **arrays)

    @staticmethod
    def load(path: str | Path) -> "ClassConditionalObsModel":
        z = np.load(Path(path))
        meta = json.loads(bytes(z["meta"].tobytes()).decode())
        m = ClassConditionalObsModel(int(meta["n_bins"]))
        m.n_classes, m.fit_data_id, m.n_train = int(meta["n_classes"]), meta["fit_data_id"], int(meta["n_train"])
        m.edges = z["edges"]
        for name in z.files:
            if name.startswith("class_"):
                m.class_pool[int(name.split("_")[1])] = z[name]
            elif name.startswith("pool_"):
                _, c, k = name.split("_")
                m.pool.setdefault(int(c), {})[int(k)] = z[name]
        for c in range(m.n_classes):
            m.pool.setdefault(c, {})
        return m
