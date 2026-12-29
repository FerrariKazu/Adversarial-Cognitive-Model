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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


# -------------------------------------------------------------------------------------------------------- WP12b arms
# Seven image-path arms for the toy pilot (draft; generated data only, never evidence).
# Every learned arm uses one of two head sizes: small = linear, large = 1-hidden-layer MLP.
# Dense-reduced and ground-truth mask pooling share the same token budget (n_objects).
ARM_NAMES = ("oracle_attrs", "prior_only", "dense_xattn", "dense_reduced",
             "kmeans_128", "maskpool_gt", "maskpool_pred")
# Per-scene transductive clustering is a diagnostic only and is excluded from
# primary inductive baseline comparisons.
DIAGNOSTIC_ARM_NAMES = ("kmeans_128_transductive",)


class MaskPoolPredNotImplemented(NotImplementedError):
    """Legacy exception kept for import compatibility; maskpool_pred is now implemented."""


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
            nn.Linear(int(in_dim), int(hidden)),
            nn.ReLU(),
            nn.Linear(int(hidden), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def arm_names() -> Tuple[str, ...]:
    return ARM_NAMES


class _ArmBase(nn.Module):
    def __init__(self, head_size: str = "small"):
        super().__init__()
        if head_size not in ("small", "large"):
            raise ConfigError(f"unknown head_size {head_size!r}; choose 'small' or 'large'")
        self.head_size = str(head_size)

    def make_head(self, in_dim: int) -> nn.Module:
        return SmallLinearHead(in_dim) if self.head_size == "small" else LargeMLPHead(in_dim)

    def n_tokens(self) -> int:
        return 1

    def trainable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class OracleAttrsArm:
    """Analytic upper-bound diagnostic using ground-truth toy attributes and positions."""

    def __init__(self, head_size: str = "small", **_: Any):
        if head_size not in ("small", "large"):
            raise ConfigError(f"unknown head_size {head_size!r}")
        self.head_size = str(head_size)

    def n_tokens(self) -> int:
        return 0

    def trainable_params(self) -> int:
        return 0

    def predict(self, scene: Any, question_text: str) -> int:
        from .generator import answer_question
        return int(answer_question(scene, question_text))


class PriorOnlyArm(_ArmBase):
    """Question tokens only, no image features (shortcut baseline)."""

    def __init__(self, q_dim: int = 18, head_size: str = "small"):
        super().__init__(head_size)
        self.q_dim = int(q_dim)
        self.head = self.make_head(self.q_dim)

    def forward(self, q_vec: torch.Tensor) -> torch.Tensor:
        return self.head(q_vec)


class DenseXAttnArm(_ArmBase):
    """Frozen patch tokens, one learned cross-attention read-out, then the head."""

    def __init__(self, patch_dim: int = 64, q_dim: int = 18, num_heads: int = 4, head_size: str = "small"):
        super().__init__(head_size)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self.q_proj = nn.Linear(self.q_dim, self.patch_dim)
        self.attn = nn.MultiheadAttention(self.patch_dim, int(num_heads), batch_first=True)
        self.head = self.make_head(self.patch_dim + self.q_dim)

    def forward(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        query = self.q_proj(q_vec).unsqueeze(1)
        out, _ = self.attn(query, patch_tokens, patch_tokens)
        pooled = out.squeeze(1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class DenseReducedArm(_ArmBase):
    """Frozen patch tokens compressed to n_objects question-conditioned latent tokens."""

    def __init__(self, patch_dim: int = 64, q_dim: int = 18, n_tokens: int = 4,
                 num_heads: int = 4, head_size: str = "small"):
        super().__init__(head_size)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self._n_tokens = int(n_tokens)
        if self._n_tokens < 1:
            raise ConfigError("n_tokens must be at least 1")
        self.queries = nn.Parameter(torch.randn(self._n_tokens, self.patch_dim) * 0.02)
        self.q_proj = nn.Linear(self.q_dim, self.patch_dim)
        self.attn = nn.MultiheadAttention(self.patch_dim, int(num_heads), batch_first=True)
        self.head = self.make_head(self.patch_dim + self.q_dim)

    def n_tokens(self) -> int:
        return self._n_tokens

    def forward(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        b = patch_tokens.shape[0]
        q = self.queries.unsqueeze(0).expand(b, -1, -1) + self.q_proj(q_vec).unsqueeze(1)
        reduced, _ = self.attn(q, patch_tokens, patch_tokens)
        pooled = reduced.mean(dim=1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class KMeans128Arm(_ArmBase):
    """Mask-free k-means features (K=128 requested) with the common relation head.

    Primary ``kmeans_128`` receives scene features assigned to a frozen,
    train-only codebook (2-D ``(B, D)``).  The diagnostic transductive variant
    receives per-scene cluster centres (3-D ``(B, K, D)``), which are averaged.
    """

    def __init__(self, patch_dim: int = 64, q_dim: int = 18, n_clusters: int = 128,
                 head_size: str = "small"):
        super().__init__(head_size)
        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self.n_clusters = int(n_clusters)
        if self.n_clusters < 1:
            raise ConfigError("n_clusters must be at least 1")
        self.head = self.make_head(self.patch_dim + self.q_dim)

    def n_tokens(self) -> int:
        return self.n_clusters

    def forward(self, features: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        if features.ndim == 3:
            pooled = features.mean(dim=1)
        elif features.ndim == 2:
            pooled = features
        else:
            raise ValueError("k-means features must have shape (B, D) or (B, K, D)")
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class MaskPoolGtArm(_ArmBase):
    """Oracle-mask ablation: ground-truth toy masks pool the frozen patch tokens."""

    def __init__(self, obj_dim: int = 64, q_dim: int = 18, n_tokens: int = 4, head_size: str = "small"):
        super().__init__(head_size)
        self.obj_dim = int(obj_dim)
        self.q_dim = int(q_dim)
        self._n_tokens = int(n_tokens)
        self.head = self.make_head(self.obj_dim + self.q_dim)

    def n_tokens(self) -> int:
        return self._n_tokens

    def forward(self, obj_features: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        pooled = obj_features.mean(dim=1)
        return self.head(torch.cat([pooled, q_vec], dim=-1))


class MaskPoolPredArm(_ArmBase):
    """Predicted-mask pooling: four-query mask decoder + common relation head.

    The decoder consumes frozen patch tokens only and returns four predicted
    object masks.  At inference ``forward`` / ``forward_with_aux`` never take
    ground-truth masks or evaluation labels.  Decoder parameters are counted in
    the arm's capacity; during downstream QA-head training the decoder is
    frozen and only the common relation head is optimised.
    """

    def __init__(self, patch_dim: int = 64, q_dim: int = 18, n_queries: int = 4,
                 decoder_hidden: int = 128, decoder_heads: int = 4, head_size: str = "small"):
        super().__init__(head_size)
        from .mask_decoder import MASK_QUERIES, ObjectMaskDecoder

        self.patch_dim = int(patch_dim)
        self.q_dim = int(q_dim)
        self.n_queries = int(n_queries if n_queries is not None else MASK_QUERIES)
        if self.n_queries != int(MASK_QUERIES):
            raise ConfigError(f"maskpool_pred requires exactly {MASK_QUERIES} learned object queries")
        self.decoder = ObjectMaskDecoder(self.patch_dim, n_queries=self.n_queries,
                                         hidden=int(decoder_hidden), num_heads=int(decoder_heads))
        self.head = self.make_head(self.patch_dim + self.q_dim)
        self.decoder_frozen_for_downstream = False

    def n_tokens(self) -> int:
        return self.n_queries

    def trainable_params(self) -> int:
        # Parameter capacity of the arm includes the mask decoder even after it is
        # frozen for the downstream-head stage.
        return int(sum(p.numel() for p in self.parameters()))

    def freeze_decoder(self) -> None:
        self.decoder.eval()
        self.decoder.requires_grad_(False)
        self.decoder_frozen_for_downstream = True

    def trainable_downstream_params(self) -> int:
        return int(sum(p.numel() for p in self.head.parameters()))

    def forward_with_aux(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor
                         ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        from .mask_decoder import decode_predicted_masks, pool_predicted_objects, predict_object_masks

        if patch_tokens.ndim != 3:
            raise ValueError("patch_tokens must have shape (B, P, D)")
        if q_vec.ndim != 2 or int(q_vec.shape[0]) != int(patch_tokens.shape[0]):
            raise ValueError("q_vec must have shape (B, q_dim) matching patch_tokens")
        probs_rows: List[torch.Tensor] = []
        pooled_rows: List[torch.Tensor] = []
        decoded_rows: List[Dict[str, Any]] = []
        valid_indices: List[List[int]] = []
        used_fallback: List[bool] = []
        pooled_features: List[torch.Tensor] = []
        for i in range(int(patch_tokens.shape[0])):
            probs = predict_object_masks(self.decoder, patch_tokens[i])
            decoded = decode_predicted_masks(probs)
            info = pool_predicted_objects(patch_tokens[i], probs, decoded)
            probs_rows.append(probs)
            pooled_rows.append(info["pooled"])
            decoded_rows.append(decoded)
            valid_indices.append(list(info["valid_indices"]))
            used_fallback.append(bool(info["used_fallback"]))
            pooled_features.append(info["features"])
        if pooled_rows:
            pooled = torch.stack(pooled_rows, dim=0).to(dtype=q_vec.dtype, device=q_vec.device)
            mask_probs = torch.stack(probs_rows, dim=0)
            pooled_feat_tensor = torch.stack(pooled_features, dim=0)
        else:
            pooled = torch.zeros((0, self.patch_dim), dtype=q_vec.dtype, device=q_vec.device)
            mask_probs = torch.zeros((0, self.n_queries, int(patch_tokens.shape[1])))
            pooled_feat_tensor = torch.zeros((0, self.n_queries, self.patch_dim))
        logits = self.head(torch.cat([pooled, q_vec], dim=-1))
        aux = {
            "mask_probs": mask_probs,
            "decoded": decoded_rows,
            "pooled_features": pooled_feat_tensor,
            "valid_indices": valid_indices,
            "used_fallback": used_fallback,
            "any_fallback": bool(any(used_fallback)),
        }
        return logits, aux

    def forward(self, patch_tokens: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim == 2:
            if q_vec.ndim == 1:
                q_vec = q_vec.unsqueeze(0)
            logits, _ = self.forward_with_aux(patch_tokens.unsqueeze(0), q_vec)
            return logits[0]
        logits, _ = self.forward_with_aux(patch_tokens, q_vec)
        return logits


def kmeans_128_centers(patch_tokens: np.ndarray, n_clusters: int = 128, seed: int = 0,
                       n_iter: int = 5) -> np.ndarray:
    """Deterministic k-means over patch tokens; returns ``(B, K, D)`` with K capped at token count."""
    arr = np.asarray(patch_tokens, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("patch_tokens must have shape (B, P, D)")
    b, p, d = arr.shape
    if b < 1 or p < 1:
        raise ValueError("k-means needs at least one token per image")
    k_eff = max(1, min(int(n_clusters), p))
    rng = np.random.default_rng(int(seed))
    out = np.zeros((b, k_eff, d), dtype=np.float32)
    for bi in range(b):
        toks = arr[bi]
        centers = np.empty((k_eff, d), dtype=np.float32)
        first = int(rng.integers(0, p))
        centers[0] = toks[first]
        min_d2 = ((toks - centers[0]) ** 2).sum(axis=1)
        for ki in range(1, k_eff):
            total = float(min_d2.sum())
            if total <= 1e-12:
                idx = int(rng.integers(0, p))
            else:
                idx = int(rng.choice(p, p=min_d2 / total))
            centers[ki] = toks[idx]
            d2 = ((toks - centers[ki]) ** 2).sum(axis=1)
            min_d2 = np.minimum(min_d2, d2)
        for _ in range(max(0, int(n_iter))):
            dist = ((toks ** 2).sum(axis=1)[:, None] + (centers ** 2).sum(axis=1)[None, :]
                    - 2.0 * toks @ centers.T)
            labels = dist.argmin(axis=1)
            new = centers.copy()
            for ki in range(k_eff):
                mask = labels == ki
                if mask.any():
                    new[ki] = toks[mask].mean(axis=0)
            if np.allclose(new, centers):
                centers = new
                break
            centers = new
        out[bi] = centers
    return out


_CHUNK_ROWS = 16384          # bounds temporary memory; row-wise results are unchanged


def _sq_dist_to(arr: np.ndarray, center: np.ndarray) -> np.ndarray:
    out = np.empty(arr.shape[0], dtype=np.float32)
    for s in range(0, arr.shape[0], _CHUNK_ROWS):
        diff = arr[s:s + _CHUNK_ROWS] - center
        out[s:s + _CHUNK_ROWS] = (diff * diff).sum(axis=1)
    return out


def _nearest(arr: np.ndarray, centers: np.ndarray) -> np.ndarray:
    labels = np.empty(arr.shape[0], dtype=np.int64)
    c2 = (centers ** 2).sum(axis=1)[None, :]
    for s in range(0, arr.shape[0], _CHUNK_ROWS):
        block = arr[s:s + _CHUNK_ROWS]
        labels[s:s + _CHUNK_ROWS] = ((block ** 2).sum(axis=1)[:, None] + c2
                                     - 2.0 * block @ centers.T).argmin(axis=1)
    return labels


def fit_kmeans_codebook(tokens: np.ndarray, n_clusters: int = 128, seed: int = 0,
                        n_iter: int = 8) -> np.ndarray:
    """Fit a deterministic k-means codebook from TRAINING patch features only.

    ``tokens`` must be 2-D ``(N_train_tokens, D)``.  The returned ``(K_eff, D)``
    codebook is frozen before any development/evaluation feature is seen; the
    cluster count is capped at the number of training tokens.  No development
    feature is accepted by this function.
    """
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("codebook fitting tokens must have shape (N, D)")
    n, d = arr.shape
    if n < 1 or d < 1:
        raise ValueError("codebook fitting needs at least one token and feature dimension")
    if int(n_clusters) < 1:
        raise ValueError("n_clusters must be at least 1")
    k_eff = max(1, min(int(n_clusters), n))
    rng = np.random.default_rng(int(seed))
    centers = np.empty((k_eff, d), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = arr[first]
    min_d2 = _sq_dist_to(arr, centers[0])
    for ki in range(1, k_eff):
        total = float(min_d2.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=min_d2 / total))
        centers[ki] = arr[idx]
        d2 = _sq_dist_to(arr, centers[ki])
        min_d2 = np.minimum(min_d2, d2)
    for _ in range(max(0, int(n_iter))):
        labels = _nearest(arr, centers)
        new = centers.copy()
        for ki in range(k_eff):
            mask = labels == ki
            if mask.any():
                new[ki] = arr[mask].mean(axis=0)
        if np.allclose(new, centers):
            centers = new
            break
        centers = new
    return centers.astype(np.float32)


def assign_to_codebook(tokens: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Assign tokens to FROZEN centroids without changing the codebook.

    ``(N, D)`` tokens return their nearest-centroid vectors ``(N, D)``.  ``(B, P, D)``
    scene patch tokens return the mean assigned centroid vector per scene
    ``(B, D)``.  The codebook is read-only here.
    """
    arr = np.asarray(tokens, dtype=np.float32)
    book = np.asarray(codebook, dtype=np.float32)
    if book.ndim != 2 or book.shape[0] < 1 or book.shape[1] < 1:
        raise ValueError("codebook must have shape (K, D) with K >= 1")
    if arr.ndim == 2:
        if arr.shape[1] != book.shape[1]:
            raise ValueError("token feature dimension does not match the codebook")
        if arr.shape[0] == 0:
            return np.zeros_like(arr, dtype=np.float32)
        dist = ((arr ** 2).sum(axis=1)[:, None] + (book ** 2).sum(axis=1)[None, :]
                - 2.0 * arr @ book.T)
        return book[dist.argmin(axis=1)].astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[2] != book.shape[1]:
            raise ValueError("token feature dimension does not match the codebook")
        b, p, d = arr.shape
        if b == 0:
            return np.zeros((0, d), dtype=np.float32)
        if p < 1:
            raise ValueError("scene features need at least one token")
        flat = arr.reshape(-1, d)
        dist = ((flat ** 2).sum(axis=1)[:, None] + (book ** 2).sum(axis=1)[None, :]
                - 2.0 * flat @ book.T)
        assigned = book[dist.argmin(axis=1)].reshape(b, p, d)
        return assigned.mean(axis=1).astype(np.float32)
    raise ValueError("tokens must have shape (N, D) or (B, P, D)")


def common_head_parameter_count(in_dim: int, head_size: str = "small") -> int:
    """Exact parameter count of the common downstream relation head."""
    if int(in_dim) < 1:
        raise ConfigError("head input dimension must be at least 1")
    if head_size == "small":
        return int(in_dim) + 1
    if head_size == "large":
        hidden = 128
        return int(in_dim) * hidden + hidden + hidden + 1
    raise ConfigError(f"unknown head_size {head_size!r}; choose 'small' or 'large'")


def build_arm(arm: str, *, patch_dim: int = 64, q_dim: Optional[int] = None,
              n_objects: int = 4, head_size: str = "small", n_clusters: int = 128,
              mask_decoder_hidden: int = 128, mask_decoder_heads: int = 4) -> Any:
    if arm not in ARM_NAMES and arm not in DIAGNOSTIC_ARM_NAMES:
        raise ConfigError(f"unknown arm {arm!r}; choose from {ARM_NAMES}")
    if head_size not in ("small", "large"):
        raise ConfigError(f"unknown head_size {head_size!r}; choose 'small' or 'large'")
    if q_dim is None:
        from .generator import question_vocab
        q_dim = len(question_vocab())
    if arm == "oracle_attrs":
        return OracleAttrsArm(head_size=head_size)
    if arm == "prior_only":
        return PriorOnlyArm(q_dim=int(q_dim), head_size=head_size)
    if arm == "dense_xattn":
        return DenseXAttnArm(patch_dim=int(patch_dim), q_dim=int(q_dim), head_size=head_size)
    if arm == "dense_reduced":
        return DenseReducedArm(patch_dim=int(patch_dim), q_dim=int(q_dim), n_tokens=int(n_objects), head_size=head_size)
    if arm in ("kmeans_128", "kmeans_128_transductive"):
        return KMeans128Arm(patch_dim=int(patch_dim), q_dim=int(q_dim), n_clusters=int(n_clusters), head_size=head_size)
    if arm == "maskpool_gt":
        return MaskPoolGtArm(obj_dim=int(patch_dim), q_dim=int(q_dim), n_tokens=int(n_objects), head_size=head_size)
    from .mask_decoder import MASK_QUERIES
    return MaskPoolPredArm(patch_dim=int(patch_dim), q_dim=int(q_dim), n_queries=int(MASK_QUERIES),
                           decoder_hidden=int(mask_decoder_hidden), decoder_heads=int(mask_decoder_heads),
                           head_size=head_size)


def arm_param_counts(arm: str, head_size: str = "small", **kw: Any) -> int:
    model = build_arm(arm, head_size=head_size, **kw)
    return int(model.trainable_params())


def arm_parameter_breakdown(arm: str, head_size: str = "small", *, patch_dim: int = 64,
                            q_dim: int = 18, n_objects: int = 4,
                            frozen_backbone_params: int = 49152, patch_tokens: int = 0,
                            effective_tokens: Optional[int] = None, kmeans_n_clusters: int = 128,
                            n_queries: int = 4, mask_decoder_hidden: int = 128,
                            mask_decoder_heads: int = 4) -> Dict[str, Any]:
    """Numerical accounting for one arm under one head size.

    The common relation head is identical across all feature arms (same input
    dimension ``patch_dim + q_dim`` and same head size).  Unavoidable differences
    in representation parameters and token capacities are reported explicitly;
    arms are NOT claimed to be globally parameter-matched.
    """
    if arm not in ARM_NAMES and arm not in DIAGNOSTIC_ARM_NAMES:
        raise ConfigError(f"unknown arm {arm!r}")
    if head_size not in ("small", "large"):
        raise ConfigError(f"unknown head_size {head_size!r}")
    from .mask_decoder import MASK_QUERIES
    model = build_arm(arm, patch_dim=int(patch_dim), q_dim=int(q_dim), n_objects=int(n_objects),
                      head_size=head_size, n_clusters=int(kmeans_n_clusters),
                      mask_decoder_hidden=int(mask_decoder_hidden), mask_decoder_heads=int(mask_decoder_heads))
    total = int(model.trainable_params())
    if arm == "oracle_attrs":
        head_input_dim = 0
        head_params = 0
        representation_params = 0
        frozen = 0
        capacity = 0
        requested = 0
        head_optimised = 0
    elif arm == "prior_only":
        head_input_dim = int(q_dim)
        head_params = common_head_parameter_count(head_input_dim, head_size)
        representation_params = 0
        frozen = 0
        capacity = 1
        requested = 1
        head_optimised = head_params
    else:
        head_input_dim = int(patch_dim) + int(q_dim)
        head_params = common_head_parameter_count(head_input_dim, head_size)
        representation_params = total - head_params
        frozen = int(frozen_backbone_params)
        if arm == "dense_xattn":
            capacity = int(patch_tokens)
            requested = int(patch_tokens)
        elif arm == "dense_reduced":
            capacity = int(n_objects)
            requested = int(n_objects)
        elif arm in ("kmeans_128", "kmeans_128_transductive"):
            requested = int(kmeans_n_clusters)
            if arm == "kmeans_128" and effective_tokens is not None:
                capacity = int(effective_tokens)
            elif int(patch_tokens) > 0:
                capacity = min(requested, int(patch_tokens))
            else:
                capacity = requested
        elif arm == "maskpool_gt":
            capacity = int(n_objects)
            requested = int(n_objects)
        elif arm == "maskpool_pred":
            capacity = int(MASK_QUERIES)
            requested = int(MASK_QUERIES)
        else:  # pragma: no cover
            capacity = int(model.n_tokens())
            requested = capacity
        head_optimised = int(model.trainable_downstream_params()) if hasattr(model, "trainable_downstream_params") else head_params
    return {
        "arm": arm,
        "head_size": head_size,
        "frozen_backbone_params": int(frozen),
        "representation_params": int(representation_params),
        "downstream_head_params": int(head_params),
        "head_input_dim": int(head_input_dim),
        "total_trainable_params": int(total),
        "head_optimised_params": int(head_optimised),
        "token_capacity": int(capacity),
        "n_tokens_requested": int(requested),
        "parameter_matched": False,
    }
