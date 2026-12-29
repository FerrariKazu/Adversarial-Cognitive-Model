"""G12 baselines B0-B4 on identical fixture inputs and equal trained head size.

Every learned baseline uses the same ``SmallHead`` (12 -> 32 -> 7) with the same
optimizer, learning rate, steps and seed.  Only the representation fed to the
head differs:

* B0_trivial_prior   : per-predicate majority class from the training split.
* B1_dense           : frozen scene-level dense features (single view) + slot one-hot.
* B2_multiview_pool  : frozen dense features pooled across views.
* B3_alt_object_centric: alternative object-centric slots built from the same
  frozen dense views (round-robin view-to-slot assignment; a fixture stand-in,
  not slot attention).
* B4_rhan_no_recurrent: RHAN object-centric features with a single pooled pass
  and no cross-object difference interaction.

All of this is harness mechanics on a generated fixture; it is not evidence
for or against any real representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.errors import ConfigError
from ..core.seed import derive_seed
from .fixture import FEATURE_DIM, PREDICATES, FixtureScene, scene_object_features
from .relation_head import relation_targets

PAIR_DIM = 12
N_VIEWS = 4
DENSE_DIM = 12


class SmallHead(nn.Module):
    """Identical trained head for every learned baseline."""

    def __init__(self, pair_dim: int = PAIR_DIM, hidden_dim: int = 32,
                 n_predicates: int = len(PREDICATES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_predicates),
        )

    def forward(self, pair_feats: torch.Tensor) -> torch.Tensor:
        return self.net(pair_feats)


@dataclass
class MajorityPrior:
    prob: np.ndarray  # (P,)


def _rng(tag: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed("g12-baseline", tag))


def _project(raw: np.ndarray, in_dim: int, tag: str) -> np.ndarray:
    """Fixed, untrained projection to PAIR_DIM so every head has the same size."""
    p = _rng(f"proj:{tag}:{in_dim}").normal(0.0, 1.0 / np.sqrt(max(in_dim, 1)), size=(in_dim, PAIR_DIM))
    return raw.astype(np.float32) @ p.astype(np.float32)


def frozen_dense_views(scene: FixtureScene, dim: int = DENSE_DIM) -> np.ndarray:
    """Frozen dense features for N_VIEWS views: a deterministic projection of the whole scene."""
    feats = scene_object_features(scene)  # (N, FEATURE_DIM); relations never read
    flat = feats.reshape(-1).astype(np.float32)
    p = _rng("dense-encoder").normal(0.0, 1.0 / np.sqrt(max(flat.size, 1)), size=(flat.size, dim))
    shared = flat @ p.astype(np.float32)
    views = []
    rng = _rng(f"view-noise:{scene.scene_id}")
    for _ in range(N_VIEWS):
        views.append(shared + rng.normal(0.0, 0.02, size=dim).astype(np.float32))
    return np.stack(views).astype(np.float32)


def _onehot(i: int, n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def _raw_pair(kind: str, scene: FixtureScene, i: int, j: int) -> np.ndarray:
    n = len(scene.objects)
    obj = scene_object_features(scene)
    if kind == "B4_rhan_no_recurrent":
        return np.concatenate([obj[i], obj[j]])
    if kind == "B1_dense":
        dense = frozen_dense_views(scene)[0]
        return np.concatenate([dense, _onehot(i, n), _onehot(j, n)])
    if kind == "B2_multiview_pool":
        dense = frozen_dense_views(scene).mean(axis=0)
        return np.concatenate([dense, _onehot(i, n), _onehot(j, n)])
    if kind == "B3_alt_object_centric":
        views = frozen_dense_views(scene)
        slots = np.stack([views[k % N_VIEWS] for k in range(n)])
        return np.concatenate([slots[i], slots[j], slots[i] - slots[j]])
    raise ConfigError(f"unknown baseline {kind!r}")


def baseline_names() -> Tuple[str, ...]:
    return ("B0_trivial_prior", "B1_dense", "B2_multiview_pool", "B3_alt_object_centric", "B4_rhan_no_recurrent")


def _pair_tensor(kind: str, scenes: Sequence[FixtureScene]) -> torch.Tensor:
    if not scenes:
        raise ConfigError("at least one scene is required")
    n = len(scenes[0].objects)
    if any(len(s.objects) != n for s in scenes):
        raise ConfigError("all scenes in a batch must have the same number of objects")
    rows = []
    for scene in scenes:
        mat = np.zeros((n, n, PAIR_DIM), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                raw = _raw_pair(kind, scene, i, j)
                mat[i, j] = _project(raw, raw.size, kind)
        rows.append(mat)
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def train_baseline(kind: str, train_scenes: Sequence[FixtureScene], *, steps: int = 60,
                   seed: int = 0, hidden_dim: int = 32, lr: float = 0.02):
    if kind not in baseline_names():
        raise ConfigError(f"unknown baseline {kind!r}; choose from {baseline_names()}")
    if not train_scenes:
        raise ConfigError("training needs at least one scene")
    y = relation_targets(train_scenes)
    n_pred = len(PREDICATES)
    if kind == "B0_trivial_prior":
        n = len(train_scenes[0].objects)
        mask = ~np.eye(n, dtype=bool)
        vals = y[:, mask, :]
        return MajorityPrior(prob=vals.mean(axis=(0, 1)).astype(np.float32))
    torch.manual_seed(int(seed))
    x = _pair_tensor(kind, train_scenes)
    yt = torch.tensor(y, dtype=torch.float32)
    model = SmallHead(pair_dim=PAIR_DIM, hidden_dim=hidden_dim, n_predicates=n_pred)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    b, n = x.shape[0], x.shape[1]
    mask = (~torch.eye(n, dtype=torch.bool)).unsqueeze(-1).expand(b, n, n, n_pred)
    model.train()
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        loss = (loss * mask.float()).sum() / mask.float().sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_baseline(kind: str, model, scenes: Sequence[FixtureScene], *, threshold: float = 0.5) -> np.ndarray:
    if kind not in baseline_names():
        raise ConfigError(f"unknown baseline {kind!r}")
    if kind == "B0_trivial_prior":
        n = len(scenes[0].objects)
        out = []
        for _ in scenes:
            pred = np.broadcast_to(model.prob[None, None, :] >= 0.5, (n, n, len(PREDICATES))).copy()
            pred[np.arange(n), np.arange(n), :] = False
            out.append(pred)
        return np.stack(out)
    with torch.no_grad():
        probs = torch.sigmoid(model(_pair_tensor(kind, scenes))).numpy()
    pred = probs >= float(threshold)
    n = pred.shape[1]
    pred[:, np.arange(n), np.arange(n), :] = False
    return pred


def per_scene_accuracy(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-scene mean element accuracy over off-diagonal ordered pairs and predicates."""
    n = pred.shape[1]
    mask = ~np.eye(n, dtype=bool)
    p = pred[:, mask, :]
    t = target[:, mask, :]
    return (p == t).mean(axis=(1, 2)).astype(float)

# ---------------------------------------------------------------------------
# Work package 12b-3: image-path arms and heads
# ---------------------------------------------------------------------------

import math as _math

ARM_NAMES = ("oracle_attrs", "prior_only", "dense_xattn", "dense_reduced",
             "kmeans_128", "maskpool_gt", "maskpool_pred")


class MaskPoolPredNotImplemented(NotImplementedError):
    pass


class SmallLinearHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Linear(int(in_dim), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LargeMLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden)), nn.ReLU(),
            nn.Linear(int(hidden), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def arm_names() -> Tuple[str, ...]:
    return ARM_NAMES


class _BaseArm(nn.Module):
    def __init__(self, head_size: str = "small", in_dim: int = 8):
        super().__init__()
        self.head_size = str(head_size)
        self.in_dim = int(in_dim)
        self._head = None

    def make_head(self, in_dim: int) -> nn.Module:
        if self.head_size == "small":
            return SmallLinearHead(in_dim)
        return LargeMLPHead(in_dim)

    def n_tokens(self) -> int:
        return 1

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class OracleAttrsArm(_BaseArm):
    def __init__(self, attr_dim: int = 32, q_dim: int = 16, head_size: str = "small"):
        super().__init__(head_size, attr_dim + q_dim)
        self.attr_dim = int(attr_dim)
        self.q_dim = int(q_dim)
        self.head = self.make_head(self.attr_dim + self.q_dim)

    def forward(self, attr_vec: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([attr_vec, q_vec], dim=-1))


class PriorOnlyArm(_BaseArm):
    def __init__(self, q_dim: int = 16, head_size: str = "small"):
        super().__init__(head_size, q_dim)
        self.q_dim = int(q_dim)
        self.head = self.make_head(self.q_dim)

    def forward(self, q_vec: torch.Tensor) -> torch.Tensor:
        return self.head(q_vec)


class DenseXAttnArm(_BaseArm):
    def __init__(self, patch_dim: int = 64, q_dim: int = 16, num_heads: int = 4, head_size: str = "small"):
        super().__init__(head_size, patch_dim + q_dim)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self.q_proj = nn.Linear(q_dim, patch_dim)
        self.attn = nn.MultiheadAttention(patch_dim, num_heads, batch_first=True)
        self.head = self.make_head(patch_dim + q_dim)

    def forward(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        qe = self.q_proj(q_vec).unsqueeze(1)
        out, _ = self.attn(qe, patch_tokens, patch_tokens)
        pooled = out.squeeze(1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class DenseReducedArm(_BaseArm):
    def __init__(self, patch_dim: int = 64, q_dim: int = 16, n_tokens: int = 4,
                 num_heads: int = 4, head_size: str = "small"):
        super().__init__(head_size, patch_dim + q_dim)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self._n_tokens = int(n_tokens)
        self.queries = nn.Parameter(torch.randn(self._n_tokens, patch_dim) * 0.02)
        self.attn = nn.MultiheadAttention(patch_dim, num_heads, batch_first=True)
        self.q_proj = nn.Linear(q_dim, patch_dim)
        self.head = self.make_head(patch_dim + q_dim)

    def n_tokens(self) -> int:
        return self._n_tokens

    def forward(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        b = patch_tokens.shape[0]
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        reduced, _ = self.attn(q, patch_tokens, patch_tokens)  # (b, O, D)
        pooled = reduced.mean(dim=1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class KMeans128Arm(_BaseArm):
    def __init__(self, patch_dim: int = 64, q_dim: int = 16, n_clusters: int = 128, head_size: str = "small"):
        super().__init__(head_size, patch_dim + q_dim)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self.n_clusters = int(n_clusters)
        self.head = self.make_head(patch_dim + q_dim)

    def n_tokens(self) -> int:
        return self.n_clusters

    def forward(self, cluster_centers: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        pooled = cluster_centers.mean(dim=1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class MaskPoolGtArm(_BaseArm):
    def __init__(self, obj_dim: int = 64, q_dim: int = 16, n_tokens: int = 4, head_size: str = "small"):
        super().__init__(head_size, obj_dim + q_dim)
        self.obj_dim = int(obj_dim)
        self.q_dim = int(q_dim)
        self._n_tokens = int(n_tokens)
        self.head = self.make_head(obj_dim + q_dim)

    def n_tokens(self) -> int:
        return self._n_tokens

    def forward(self, obj_features: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        pooled = obj_features.mean(dim=1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class MaskPoolPredArm(_BaseArm):
    def __init__(self, *a, **k):
        super().__init__("small", 1)

    def forward(self, *a, **k):
        raise MaskPoolPredNotImplemented("predicted masks are not available yet (needs segmenter choice and licence check)")


def kmeans_128_centers(patch_tokens: np.ndarray, n_clusters: int = 128, seed: int = 0) -> np.ndarray:
    """K-means over patch tokens into n_clusters per image (no masks). Returns (B, K, D)."""
    rng = np.random.default_rng(seed)
    B, P, D = patch_tokens.shape
    K = min(int(n_clusters), P)
    out = np.zeros((B, K, D), dtype=np.float32)
    for bi in range(B):
        toks = patch_tokens[bi]
        # simple kmeans++ init + few iterations
        idx = [int(rng.integers(0, P))]
        for _ in range(1, K):
            d2 = np.min(((toks[:, None, :] - toks[idx][None, :, :]) ** 2).sum(axis=2), axis=1)
            probs = d2 / (d2.sum() + 1e-12)
            idx.append(int(rng.choice(P, p=probs)))
        centers = toks[idx].copy()
        for _ in range(5):
            dist = ((toks[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = dist.argmin(axis=1)
            for k in range(K):
                m = labels == k
                if m.any():
                    centers[k] = toks[m].mean(axis=0)
        out[bi] = centers.astype(np.float32)
    return out


def build_arm(arm: str, *, patch_dim: int = 64, q_dim: int = 16, n_objects: int = 4,
              head_size: str = "small") -> nn.Module:
    if arm == "oracle_attrs":
        return OracleAttrsArm(attr_dim=patch_dim, q_dim=q_dim, head_size=head_size)
    if arm == "prior_only":
        return PriorOnlyArm(q_dim=q_dim, head_size=head_size)
    if arm == "dense_xattn":
        return DenseXAttnArm(patch_dim=patch_dim, q_dim=q_dim, head_size=head_size)
    if arm == "dense_reduced":
        return DenseReducedArm(patch_dim=patch_dim, q_dim=q_dim, n_tokens=n_objects, head_size=head_size)
    if arm == "kmeans_128":
        return KMeans128Arm(patch_dim=patch_dim, q_dim=q_dim, head_size=head_size)
    if arm == "maskpool_gt":
        return MaskPoolGtArm(obj_dim=patch_dim, q_dim=q_dim, n_tokens=n_objects, head_size=head_size)
    if arm == "maskpool_pred":
        return MaskPoolPredArm()
    raise ConfigError(f"unknown arm {arm!r}")


# question encoding helpers
QUESTION_COLOR_COUNT = 6
def _toy_vocab():
    try:
        from .generator import TOY_COLORS, TOY_SHAPES, TOY_MATERIALS
    except Exception:
        TOY_COLORS = ("red", "blue", "green", "yellow", "purple", "orange")
        TOY_SHAPES = ("cube", "sphere", "cylinder", "cone")
        TOY_MATERIALS = ("matte", "shiny")
    return TOY_COLORS, TOY_SHAPES, TOY_MATERIALS


def question_vocab() -> List[str]:
    colors, shapes, materials = _toy_vocab()
    preds = ["left_of", "right_of", "above", "below"]
    toks = list(colors) + list(shapes) + list(materials) + preds + ["existence", "attribute", "relation"]
    return toks


def encode_question(text: str) -> np.ndarray:
    vocab = question_vocab()
    idx = {t: i for i, t in enumerate(vocab)}
    v = np.zeros(len(vocab), dtype=np.float32)
    for tok in text.lower().split():
        if tok in idx:
            v[idx[tok]] = 1.0
    return v


def generate_questions(scene) -> List[Tuple[str, int]]:
    """Return list of (question_text, answer_bit) for a toy scene."""
    objs = list(scene.objects) if hasattr(scene, "objects") else []
    # attribute table fallback
    if not objs and hasattr(scene, "attribute_table"):
        objs = scene.attribute_table
    colors, shapes, materials = _toy_vocab()
    qs = []
    # existence
    if objs:
        o0 = objs[0]
        c = getattr(o0, "color", o0.get("color") if isinstance(o0, dict) else None)
        s = getattr(o0, "shape", o0.get("shape") if isinstance(o0, dict) else None)
        if c is not None and s is not None:
            ans = 1 if any((getattr(o, "color", o.get("color") if isinstance(o, dict) else None) == c and
                            getattr(o, "shape", o.get("shape") if isinstance(o, dict) else None) == s) for o in objs) else 0
            qs.append((f"existence is there a {c} {s}", ans))
    # a negative existence
    qs.append(("existence is there a purple cone", 0))
    # relation question
    if len(objs) >= 2:
        a = objs[0]; b = objs[1]
        sa = getattr(a, "shape", a.get("shape") if isinstance(a, dict) else None)
        sb = getattr(b, "shape", b.get("shape") if isinstance(b, dict) else None)
        if sa is not None and sb is not None:
            rels = getattr(scene, "relations", ())
            hit = any((str(getattr(r, "subject", r[0] if isinstance(r, tuple) else "")).endswith("0") or True) and
                      str(getattr(r, "predicate", r[1] if isinstance(r, tuple) else "")) == "left_of"
                      for r in rels)
            # compute from positions if possible
            try:
                ax = getattr(a, "x", a.get("position_3d", [0, 0, 0])[0] if isinstance(a, dict) else 0)
                bx = getattr(b, "x", b.get("position_3d", [0, 0, 0])[0] if isinstance(b, dict) else 0)
                ans = 1 if ax < bx - 0.1 else 0
            except Exception:
                ans = int(hit)
            qs.append((f"relation is the {sa} left of the {sb}", ans))
    return qs


def arm_param_counts(arm: str, head_size: str = "small", **kw) -> int:
    m = build_arm(arm, head_size=head_size, **kw)
    if arm == "maskpool_pred":
        return 0
    return int(m.trainable_params())
