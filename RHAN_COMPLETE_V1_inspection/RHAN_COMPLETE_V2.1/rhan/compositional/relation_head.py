"""Small relation head over object-centric features (G12 work package 12c).

The head takes per-object feature vectors (as produced from object-centric
representations) and predicts the predicates that hold for every ordered pair.
It NEVER receives ground-truth scene graphs: ground truth is used only as a
training target and for evaluation.  Compositional queries are answered by
programmatic intersection over PREDICTED relations, never by a language-model
judge.  The module is opt-in and is not connected to the default pipeline.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.errors import ConfigError
from .fixture import FEATURE_DIM, PREDICATES, FixtureScene, scene_object_features

PREDICATE_INDEX = {p: i for i, p in enumerate(PREDICATES)}


class RelationHead(nn.Module):
    """Pairwise multi-label relation predictor with a shared pair MLP."""

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = 32,
                 n_predicates: int = len(PREDICATES)):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_predicates = int(n_predicates)
        self.pair_dim = 4 * self.feature_dim
        self.net = nn.Sequential(
            nn.Linear(self.pair_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_predicates),
        )

    def forward(self, obj_feats: torch.Tensor) -> torch.Tensor:
        """obj_feats: (B, N, D) -> logits (B, N, N, P)."""
        if obj_feats.ndim != 3:
            raise ConfigError(f"RelationHead expects (B, N, D), got {tuple(obj_feats.shape)}")
        b, n, d = obj_feats.shape
        fi = obj_feats.unsqueeze(2).expand(b, n, n, d)
        fj = obj_feats.unsqueeze(1).expand(b, n, n, d)
        pair = torch.cat([fi, fj, fi - fj, fi * fj], dim=-1)
        return self.net(pair)


def _feature_stack(scenes: Sequence[FixtureScene], *, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    if not scenes:
        raise ConfigError("at least one scene is required")
    mats = [scene_object_features(s, noise=noise, seed=seed + i) for i, s in enumerate(scenes)]
    ns = {m.shape[0] for m in mats}
    if len(ns) != 1:
        raise ConfigError(f"all scenes in a batch must have the same number of objects, got {sorted(ns)}")
    return np.stack(mats).astype(np.float32)


def relation_targets(scenes: Sequence[FixtureScene]) -> np.ndarray:
    """Ground-truth multi-label targets (B, N, N, P), float32.  Used for target/eval only."""
    if not scenes:
        raise ConfigError("at least one scene is required")
    n = len(scenes[0].objects)
    if any(len(s.objects) != n for s in scenes):
        raise ConfigError("all scenes in a batch must have the same number of objects")
    out = np.zeros((len(scenes), n, n, len(PREDICATES)), dtype=np.float32)
    for b, scene in enumerate(scenes):
        index = {o.id: i for i, o in enumerate(scene.objects)}
        for r in scene.relations:
            if r.subject in index and r.object in index and r.predicate in PREDICATE_INDEX:
                out[b, index[r.subject], index[r.object], PREDICATE_INDEX[r.predicate]] = 1.0
    return out


def _offdiag_mask(n: int, device=None) -> torch.Tensor:
    return (~torch.eye(n, dtype=torch.bool, device=device)).unsqueeze(-1)


def train_relation_head(scenes: Sequence[FixtureScene], *, steps: int = 60, seed: int = 0,
                        hidden_dim: int = 32, lr: float = 0.02, noise: float = 0.05) -> RelationHead:
    """Train on ``scenes`` with a deterministic seed.  Deterministic CPU execution for fixtures."""
    if not scenes:
        raise ConfigError("training needs at least one scene")
    torch.manual_seed(int(seed))
    x = torch.tensor(_feature_stack(scenes, noise=noise, seed=seed), dtype=torch.float32)
    y = torch.tensor(relation_targets(scenes), dtype=torch.float32)
    model = RelationHead(feature_dim=FEATURE_DIM, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[1]
    mask = _offdiag_mask(n).expand(x.shape[0], n, n, len(PREDICATES))
    model.train()
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        loss = (loss * mask.float()).sum() / mask.float().sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_matrix(model: RelationHead, scenes: Sequence[FixtureScene], *, threshold: float = 0.5,
                   noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """Predicted boolean relation matrix (B, N, N, P).  Input is features only."""
    if not scenes:
        raise ConfigError("at least one scene is required")
    with torch.no_grad():
        x = torch.tensor(_feature_stack(scenes, noise=noise, seed=seed), dtype=torch.float32)
        probs = torch.sigmoid(model(x)).numpy()
    pred = probs >= float(threshold)
    n = pred.shape[1]
    pred[:, np.arange(n), np.arange(n), :] = False
    return pred


def predict_relations(model: RelationHead, scene: FixtureScene, *, threshold: float = 0.5,
                      noise: float = 0.05, seed: int = 0) -> Tuple:
    """Predicted relations of one scene, as sorted ``FixtureRelation`` objects."""
    from .fixture import FixtureRelation

    mat = predict_matrix(model, [scene], threshold=threshold, noise=noise, seed=seed)[0]
    out: List[FixtureRelation] = []
    for i, oi in enumerate(scene.objects):
        for j, oj in enumerate(scene.objects):
            if i == j:
                continue
            for p, pred in enumerate(PREDICATES):
                if mat[i, j, p]:
                    out.append(FixtureRelation(oi.id, pred, oj.id))
    return tuple(sorted(set(out), key=lambda r: (r.subject, r.predicate, r.object)))


def answer_query(predicted_relations: Iterable, constraints: Sequence[Tuple[str, str, str]]) -> List[str]:
    """Answer a query by intersecting sets derived ONLY from predicted relations.

    Each constraint is ``(predicate, reference_id, role)`` with ``role`` equal
    to ``"subject"`` (find X with ``X <predicate> reference_id``) or
    ``"object"`` (find X with ``reference_id <predicate> X``).  An empty query
    or an unknown role is a configuration error.  Ground-truth relations are
    never accepted here.
    """
    rels = list(predicted_relations)
    if not constraints:
        raise ConfigError("a compositional query needs at least one constraint")
    candidates = None
    for predicate, ref, role in constraints:
        if role == "subject":
            here = {r.subject for r in rels if r.predicate == predicate and r.object == ref}
        elif role == "object":
            here = {r.object for r in rels if r.predicate == predicate and r.subject == ref}
        else:
            raise ConfigError(f"unknown query role {role!r}; use 'subject' or 'object'")
        candidates = here if candidates is None else (candidates & here)
    return sorted(candidates or set())


def relation_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean element accuracy over off-diagonal pairs and predicates."""
    n = pred.shape[1]
    mask = ~np.eye(n, dtype=bool)
    p = pred[:, mask, :]
    t = target[:, mask, :]
    return float((p == t).mean()) if p.size else float("nan")
