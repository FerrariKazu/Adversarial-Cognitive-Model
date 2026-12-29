"""Four-query object-mask decoder for the isolated G12 ``maskpool_pred`` arm (WP12b).

This is an experimental G12 component only.  It is not imported by RHAN's
production pipeline.  The decoder maps frozen patch tokens to four object
queries and four per-patch mask logits per image.  Ground-truth masks supervise
training only (Hungarian matching + BCE/Dice); evaluation predictions use patch
tokens only and never receive evaluation ground-truth masks.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

MASK_QUERIES = 4


class ObjectMaskDecoder(nn.Module):
    """Learned object queries decoded against frozen patch tokens -> one mask-logit map per query."""

    MAX_PATCHES = 1024
    N_LAYERS = 3

    def __init__(self, patch_dim: int, n_queries: int = MASK_QUERIES, hidden: int = 128,
                 num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if int(patch_dim) < 1 or int(hidden) < 1:
            raise ValueError("patch_dim and hidden must be positive")
        if int(n_queries) < 1:
            raise ValueError("n_queries must be at least 1")
        if int(num_heads) < 1 or int(patch_dim) % int(num_heads) != 0:
            raise ValueError("patch_dim must be divisible by num_heads")
        if int(hidden) % int(num_heads) != 0:
            raise ValueError("hidden must be divisible by num_heads")
        self.patch_dim = int(patch_dim)
        self.n_queries = int(n_queries)
        self.hidden = d = int(hidden)
        self.memory_in = nn.Sequential(nn.LayerNorm(self.patch_dim), nn.Linear(self.patch_dim, d))
        self.patch_pos = nn.Parameter(torch.randn(self.MAX_PATCHES, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(self.n_queries, d))
        layer = nn.TransformerDecoderLayer(d, int(num_heads), 2 * d, float(dropout), "gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, self.N_LAYERS)
        self.pixel = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.mask_embed = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.mask_bias = nn.Parameter(torch.full((self.n_queries,), -2.0))

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3 or int(patch_tokens.shape[-1]) != self.patch_dim:
            raise ValueError(f"patch_tokens must have shape (B, P, {self.patch_dim})")
        b, p, _d = patch_tokens.shape
        if p > self.MAX_PATCHES:
            raise ValueError(f"at most {self.MAX_PATCHES} patch tokens are supported; got {p}")
        memory = self.memory_in(patch_tokens) + self.patch_pos[:p]
        h = self.decoder(self.queries.unsqueeze(0).expand(b, -1, -1), memory)
        logits = torch.einsum("bqd,bpd->bqp", self.mask_embed(h), self.pixel(memory))
        return logits / math.sqrt(self.hidden) + self.mask_bias.view(1, -1, 1)


def _as_2d_masks(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim == 1:
        return masks.unsqueeze(0)
    if masks.ndim != 2:
        raise ValueError("masks must have shape (M, P)")
    return masks


def mask_iou_matrix(pred_probs: torch.Tensor, gt_masks: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """IoU between hard predicted masks (Q, P) and ground-truth masks (M, P)."""
    pred = _as_2d_masks(pred_probs) > float(threshold)
    gt = _as_2d_masks(gt_masks) > 0.5
    pred_f, gt_f = pred.to(torch.float32), gt.to(torch.float32)
    inter = pred_f @ gt_f.T
    union = pred_f.sum(1, keepdim=True) + gt_f.sum(1, keepdim=True).T - inter
    return torch.where(union > 0, inter / union.clamp(min=1e-8), torch.zeros_like(inter))


def hungarian_match_masks(pred_probs: torch.Tensor, gt_masks: torch.Tensor, threshold: float = 0.5
                          ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hungarian matching between Q predicted masks and M ground-truth masks.

    Returns ``(row_indices, gt_indices, iou_matrix)``.  With M=0 the matches are empty.
    """
    probs = _as_2d_masks(pred_probs)
    gt = _as_2d_masks(gt_masks)
    q = int(probs.shape[0])
    m = int(gt.shape[0])
    if m == 0 or q == 0:
        return (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                torch.zeros((q, m), dtype=probs.dtype, device=probs.device))
    iou = mask_iou_matrix(probs, gt, threshold=threshold)
    rows, cols = linear_sum_assignment(-iou.detach().cpu().numpy().astype(float))
    return (torch.as_tensor(rows, dtype=torch.long), torch.as_tensor(cols, dtype=torch.long), iou)


def _dice_from_probs(probs: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    inter = (probs * target).sum()
    return 1.0 - (2.0 * inter + eps) / (probs.sum() + target.sum() + eps)


def mask_bce_dice_loss(logits: torch.Tensor, gt_masks: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Hungarian-matched BCE + Dice loss for one image.

    ``logits`` is ``(Q, P)`` and ``gt_masks`` is ``(M, P)``.  ``Q - M`` unmatched
    prediction queries (or all Q when M=0) are pushed toward all-zero targets, so
    superfluous/empty queries are suppressed.  If M > Q, unmatched ground-truth
    masks have no query and are reported by the caller's scoring, not silently
    treated as negatives.
    """
    logits = _as_2d_masks(logits)
    gt = _as_2d_masks(gt_masks)
    q, p = int(logits.shape[0]), int(logits.shape[1])
    if q == 0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    probs = torch.sigmoid(logits)
    if int(gt.shape[0]) == 0:
        zeros = torch.zeros(p, dtype=logits.dtype, device=logits.device)
        losses = [F.binary_cross_entropy_with_logits(logits[i], zeros) + _dice_from_probs(probs[i], zeros)
                  for i in range(q)]
        return torch.stack(losses).mean()
    target = gt.to(dtype=logits.dtype, device=logits.device).clamp(0.0, 1.0)
    with torch.no_grad():
        n_pix = float(p)
        bce = (F.softplus(-logits) @ target.T + F.softplus(logits) @ (1.0 - target).T) / n_pix
        dice = 1.0 - (2.0 * probs @ target.T + 1.0) / (probs.sum(1)[:, None] + target.sum(1)[None, :] + 1.0)
        cost = (bce + dice).cpu().numpy().astype(float)
    rows_np, cols_np = linear_sum_assignment(cost)
    rows, cols = torch.as_tensor(rows_np), torch.as_tensor(cols_np)
    matched = set(int(r) for r in rows.tolist())
    losses: List[torch.Tensor] = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        losses.append(F.binary_cross_entropy_with_logits(logits[r], target[c])
                      + _dice_from_probs(probs[r], target[c]))
    zeros = torch.zeros(p, dtype=logits.dtype, device=logits.device)
    for r in range(q):
        if r not in matched:
            losses.append(F.binary_cross_entropy_with_logits(logits[r], zeros)
                          + _dice_from_probs(probs[r], zeros))
    return torch.stack(losses).mean()


def decode_predicted_masks(probs: torch.Tensor, *, min_coverage: float = 0.5,
                           mask_threshold: float = 0.5, confidence_threshold: float = 0.75,
                           duplicate_iou: float = 0.9) -> Dict[str, Any]:
    """Turn four mask probabilities into explicit quality flags without ground-truth access."""
    p = probs.detach().clamp(0.0, 1.0)
    if p.ndim != 2:
        raise ValueError("predicted mask probabilities must have shape (Q, P)")
    q = int(p.shape[0])
    hard = p > float(mask_threshold)
    coverages = [float(p[i].sum().item()) if p.shape[1] else 0.0 for i in range(q)]
    confidences = [float(p[i].max().item()) if p.shape[1] else 0.0 for i in range(q)]
    hard_sums = [int(hard[i].sum().item()) for i in range(q)]
    empty = [bool(hard_sums[i] == 0 or coverages[i] <= 1e-8) for i in range(q)]
    low_coverage = [bool(coverages[i] < float(min_coverage)) for i in range(q)]
    low_confidence = [bool(confidences[i] < float(confidence_threshold)) for i in range(q)]
    duplicate = [False] * q
    duplicate_of: List[Optional[int]] = [None] * q
    order = sorted(range(q), key=lambda i: (-coverages[i], -confidences[i], i))
    kept: List[int] = []
    for i in order:
        if empty[i]:
            continue
        is_duplicate = False
        for k in kept:
            inter = float((hard[i] & hard[k]).sum().item())
            union = float((hard[i] | hard[k]).sum().item())
            iou = inter / union if union > 0 else 0.0
            if iou >= float(duplicate_iou):
                duplicate[i] = True
                duplicate_of[i] = k
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(i)
    low_quality = [bool(empty[i] or low_coverage[i] or low_confidence[i] or duplicate[i]) for i in range(q)]
    valid_indices = [i for i in range(q) if not low_quality[i]]
    low_quality_indices = [i for i in range(q) if low_quality[i]]
    return {
        "n_queries": q,
        "probs": p,
        "hard_masks": hard,
        "coverages": coverages,
        "confidences": confidences,
        "empty": empty,
        "low_coverage": low_coverage,
        "low_confidence": low_confidence,
        "duplicate": duplicate,
        "duplicate_of": duplicate_of,
        "low_quality": low_quality,
        "low_quality_indices": low_quality_indices,
        "valid_indices": valid_indices,
        "valid_count": len(valid_indices),
        "fallback_required": len(valid_indices) == 0,
    }


def pool_predicted_objects(patch_tokens: torch.Tensor, probs: torch.Tensor,
                           decoded: Dict[str, Any]) -> Dict[str, Any]:
    """Pool patch tokens with valid predicted masks; invalid slots are zeroed.

    Empty, duplicate, low-coverage or low-confidence masks are excluded from the
    pooled representation.  If no query is valid, the pooled feature is the
    explicit global patch mean (fallback).  The full Q-slot feature tensor is
    returned so slot identity stays explicit.
    """
    tokens = patch_tokens.detach() if patch_tokens.ndim == 2 else patch_tokens
    if tokens.ndim != 2:
        raise ValueError("patch_tokens must have shape (P, D)")
    p, d = tokens.shape
    prob = probs.detach().clamp(0.0, 1.0)
    q = int(prob.shape[0])
    valid = set(int(i) for i in decoded.get("valid_indices", []))
    rows: List[torch.Tensor] = []
    valid_rows: List[torch.Tensor] = []
    for i in range(q):
        if i in valid:
            weights = prob[i].to(dtype=tokens.dtype, device=tokens.device)
            denom = weights.sum()
            if float(denom.item()) > 1e-8:
                vec = (weights.unsqueeze(-1) * tokens).sum(0) / denom
            else:
                vec = torch.zeros(d, dtype=tokens.dtype, device=tokens.device)
                valid.discard(i)
        else:
            vec = torch.zeros(d, dtype=tokens.dtype, device=tokens.device)
        rows.append(vec)
    features = torch.stack(rows) if rows else torch.zeros((0, d), dtype=tokens.dtype, device=tokens.device)
    used_indices = sorted(valid)
    if used_indices:
        pooled = features[used_indices].mean(0)
        used_fallback = False
    else:
        pooled = tokens.mean(0)
        used_fallback = True
    return {"features": features, "pooled": pooled, "valid_indices": used_indices,
            "used_fallback": used_fallback, "n_valid": len(used_indices)}


@torch.no_grad()
def predict_object_masks(decoder: nn.Module, patch_tokens: torch.Tensor) -> torch.Tensor:
    """Inference-only mask probabilities; the signature has no ground-truth mask input."""
    decoder.eval()
    if patch_tokens.ndim == 2:
        out = torch.sigmoid(decoder(patch_tokens.unsqueeze(0)))
        return out[0]
    if patch_tokens.ndim != 3:
        raise ValueError("patch_tokens must have shape (P, D) or (B, P, D)")
    return torch.sigmoid(decoder(patch_tokens))


def segmentation_quality_from_predictions(probs: torch.Tensor, gt_masks: torch.Tensor, *,
                                          min_coverage: float = 0.5, mask_threshold: float = 0.5,
                                          confidence_threshold: float = 0.75,
                                          duplicate_iou: float = 0.9) -> Dict[str, Any]:
    """Score predicted masks against ground-truth masks (ground truth is a reference only)."""
    p = _as_2d_masks(probs)
    gt = _as_2d_masks(gt_masks)
    q, m = int(p.shape[0]), int(gt.shape[0])
    decoded = decode_predicted_masks(p, min_coverage=min_coverage, mask_threshold=mask_threshold,
                                     confidence_threshold=confidence_threshold, duplicate_iou=duplicate_iou)
    rows, cols, iou = hungarian_match_masks(p, gt, threshold=mask_threshold)
    matched_ious = [float(iou[int(r), int(c)].item()) for r, c in zip(rows.tolist(), cols.tolist())]
    true_positive = sum(1 for v in matched_ious if v >= 0.5)
    return {
        "n_gt_masks": m,
        "n_pred_masks": q,
        "matched_pairs": len(matched_ious),
        "n_true_positive_masks": int(true_positive),
        "detection_recall_iou50": (true_positive / m) if m else 0.0,
        "prediction_precision_iou50": (true_positive / q) if q else 0.0,
        "mean_matched_iou": (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0,
        "min_matched_iou": min(matched_ious) if matched_ious else None,
        "max_matched_iou": max(matched_ious) if matched_ious else None,
        "mean_coverage": float(sum(decoded["coverages"]) / q) if q else 0.0,
        "mean_confidence": float(sum(decoded["confidences"]) / q) if q else 0.0,
        "n_empty": int(sum(decoded["empty"])),
        "n_duplicate": int(sum(decoded["duplicate"])),
        "n_low_coverage": int(sum(decoded["low_coverage"])),
        "n_low_confidence": int(sum(decoded["low_confidence"])),
        "n_low_quality": int(sum(decoded["low_quality"])),
        "valid_count": int(decoded["valid_count"]),
        "fallback_required": bool(decoded["fallback_required"]),
    }


def train_mask_decoder(decoder: nn.Module, patches: torch.Tensor,
                       gt_masks: Sequence[torch.Tensor], *, steps: int = 600,
                       lr: float = 3e-4, seed: int = 0, batch_size: int = 64) -> Dict[str, Any]:
    """Train the decoder on training-scene patch tokens and ground-truth masks only."""
    if patches.ndim != 3:
        raise ValueError("patches must have shape (N, P, D)")
    if len(gt_masks) != int(patches.shape[0]):
        raise ValueError("one ground-truth mask tensor is needed per training scene")
    if int(patches.shape[0]) < 1:
        raise ValueError("training needs at least one scene")
    torch.manual_seed(int(seed))
    targets = [torch.as_tensor(g, dtype=torch.float32) for g in gt_masks]
    optimizer = torch.optim.Adam(decoder.parameters(), lr=float(lr))
    decoder.train()
    history: List[float] = []
    generator = torch.Generator().manual_seed(int(seed))
    n, bs = len(targets), max(1, int(batch_size))
    order: List[int] = []
    for _ in range(max(0, int(steps))):
        if not order:
            order = torch.randperm(n, generator=generator).tolist()
        batch, order = order[:bs], order[bs:]
        optimizer.zero_grad()
        logits = decoder(patches[torch.as_tensor(batch, device=patches.device)])
        losses = [mask_bce_dice_loss(logits[k], targets[i]) for k, i in enumerate(batch)]
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().item()))
    decoder.eval()
    return {
        "steps": int(steps),
        "loss_initial": history[0] if history else None,
        "loss_final": history[-1] if history else None,
        "loss_history": history,
        "n_train_scenes": int(patches.shape[0]),
        "n_queries": int(decoder.n_queries),
    }
