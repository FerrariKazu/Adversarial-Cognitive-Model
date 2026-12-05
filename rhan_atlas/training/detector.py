"""Training-ready 64-query detector head, L_det, gate and calibration guard.

This module does not train and does not calibrate anything by itself. It provides:

* ``QueryDetectorHead`` — 64 learned queries over frozen DINOv2 tile tokens,
  emitting objectness and boxes for exactly 64 candidates per frame;
* ``l_det`` — Hungarian-matched focal objectness + L1 + GIoU detection loss;
* ``assert_training_gate`` — refuses training unless H-0 is signed, H-4 confirms
  the seal, and the mask rule is frozen;
* ``fit_validation_temperature`` — refuses any partition other than validation.

The head is deliberately small (≈ 1 M parameters) so it can be trained on the
development train split when the gate opens, within the Track 3 compute budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from rhan_atlas.data.annotation_pipeline import SupervisionUnavailable

QUERIES = 64
TOKENS = 64


class _CrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        residual = queries
        attended, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(residual + attended)
        residual = queries
        crossed, _ = self.cross_attn(queries, memory, memory)
        queries = self.norm2(residual + crossed)
        residual = queries
        queries = self.norm3(residual + self.ffn(queries))
        return queries


class QueryDetectorHead(nn.Module):
    """64 object queries over an 8x8 tile-token grid."""

    def __init__(self, token_dim: int = 768, d_model: int = 128, layers: int = 2) -> None:
        super().__init__()
        self.token_proj = nn.Linear(token_dim, d_model)
        self.queries = nn.Parameter(torch.zeros(QUERIES, d_model))
        self.layers = nn.ModuleList(
            [
                _CrossAttentionLayer(d_model=d_model, dim_feedforward=2 * d_model)
                for _ in range(layers)
            ]
        )
        self.objectness = nn.Linear(d_model, 1)
        self.box = nn.Linear(d_model, 4)

    def reset_parameters(self, seed: int = 20261129) -> None:
        generator = torch.Generator().manual_seed(seed)
        # Module-aware initialization: normalization layers must never inherit the
        # generic one-dimensional zero initialization (which would disable them).
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0, generator=generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                for parameter in module.parameters():
                    if parameter.dim() >= 2:
                        nn.init.xavier_uniform_(parameter, gain=1.0, generator=generator)
                    else:
                        nn.init.zeros_(parameter)
        nn.init.normal_(self.queries, std=0.02, generator=generator)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or tokens.shape[1] != TOKENS:
            raise ValueError(f"tokens must be (B, {TOKENS}, D), got {tuple(tokens.shape)}")
        batch = tokens.shape[0]
        memory = self.token_proj(tokens)
        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        decoded = queries
        for layer in self.layers:
            decoded = layer(decoded, memory)
        logits = self.objectness(decoded).squeeze(-1)
        boxes = torch.sigmoid(self.box(decoded))
        return logits, boxes


def _giou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """GIoU for normalized (cx, cy, w, h) tensors of shape (N, 4)."""

    def corners(box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cx, cy, w, h = box.unbind(-1)
        return torch.stack([cx - w / 2, cy - h / 2], -1), torch.stack([cx + w / 2, cy + h / 2], -1)

    p_min, p_max = corners(pred)
    t_min, t_max = corners(target)
    inter_min = torch.maximum(p_min, t_min)
    inter_max = torch.minimum(p_max, t_max)
    inter = (inter_max - inter_min).clamp(min=0).prod(-1)
    p_area = (p_max - p_min).clamp(min=0).prod(-1)
    t_area = (t_max - t_min).clamp(min=0).prod(-1)
    union = p_area + t_area - inter
    iou = inter / union.clamp(min=1e-9)
    c_min = torch.minimum(p_min, t_min)
    c_max = torch.maximum(p_max, t_max)
    c_area = (c_max - c_min).clamp(min=0).prod(-1)
    return iou - (c_area - union) / c_area.clamp(min=1e-9)


def l_det(
    objectness_logits: torch.Tensor,
    boxes: torch.Tensor,
    targets: Sequence[torch.Tensor],
    *,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    w_l1: float = 5.0,
    w_giou: float = 2.0,
    cost_mode: str = "r2",
    objectness_target: str = "binary",
) -> dict[str, torch.Tensor]:
    """cost_mode: 'r2' or 'r3_iou'. objectness_target: 'binary' or 'iou_soft'."""
    """Hungarian-matched detection loss over one batch.

    ``targets[i]`` is a (G_i, 4) tensor of normalized (cx, cy, w, h) boxes. A frame
    with no target contributes only objectness negatives.
    """
    if objectness_logits.shape != boxes.shape[:2]:
        raise ValueError("objectness and boxes disagree on (B, Q)")
    if len(targets) != objectness_logits.shape[0]:
        raise ValueError("one target tensor per batch element is required")

    obj_losses = []
    box_losses = []
    giou_losses = []
    matched_total = 0
    for logits, pred_boxes, target in zip(objectness_logits, boxes, targets):
        target = target.to(pred_boxes.dtype).reshape(-1, 4)
        matched_pred: list[int] = []
        matched_gt: list[int] = []
        if target.shape[0] > 0:
            with torch.no_grad():
                prob = torch.sigmoid(logits).detach().cpu().numpy()
                pred_np = pred_boxes.detach().cpu().numpy()
                gt_np = target.detach().cpu().numpy()
                l1 = np.abs(pred_np[:, None, :] - gt_np[None, :, :]).sum(-1)
                # IoU between pred and gt (cx,cy,w,h)
                def _iou_matrix(p, g):
                    # p: (Q,4), g:(G,4) in cxcywh -> xyxy
                    def to_xyxy(b):
                        cx, cy, w, h = b[...,0], b[...,1], b[...,2], b[...,3]
                        return np.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], axis=-1)
                    px = to_xyxy(p); gx = to_xyxy(g)
                    # (Q,G,4)
                    inter_x1 = np.maximum(px[:,None,0], gx[None,:,0])
                    inter_y1 = np.maximum(px[:,None,1], gx[None,:,1])
                    inter_x2 = np.minimum(px[:,None,2], gx[None,:,2])
                    inter_y2 = np.minimum(px[:,None,3], gx[None,:,3])
                    iw = np.clip(inter_x2-inter_x1, 0, None)
                    ih = np.clip(inter_y2-inter_y1, 0, None)
                    inter = iw*ih
                    pa = (px[:,2]-px[:,0]).clip(0)*(px[:,3]-px[:,1]).clip(0)
                    ga = (gx[:,2]-gx[:,0]).clip(0)*(gx[:,3]-gx[:,1]).clip(0)
                    union = pa[:,None]+ga[None,:]-inter
                    return inter / np.clip(union, 1e-9, None)
                if cost_mode == "r3_iou":
                    ioum = _iou_matrix(pred_np, gt_np)
                    cost = l1 + (1.0 - ioum) - 2.0 * prob[:, None]
                else:
                    cost = l1 - 2.0 * prob[:, None]
            rows, cols = linear_sum_assignment(cost)
            matched_pred = rows.tolist()
            matched_gt = cols.tolist()

        labels = torch.zeros_like(logits)
        if matched_pred:
            if objectness_target == "iou_soft":
                # soft targets = IoU of matched pred-gt
                chosen = pred_boxes[matched_pred]
                gt = target[matched_gt]
                # IoU
                def _iou_cxcywh(a, b):
                    # a,b: (N,4)
                    ax1 = a[:,0]-a[:,2]/2; ay1=a[:,1]-a[:,3]/2
                    ax2 = a[:,0]+a[:,2]/2; ay2=a[:,1]+a[:,3]/2
                    bx1 = b[:,0]-b[:,2]/2; by1=b[:,1]-b[:,3]/2
                    bx2 = b[:,0]+b[:,2]/2; by2=b[:,1]+b[:,3]/2
                    ix1 = torch.maximum(ax1,bx1); iy1=torch.maximum(ay1,by1)
                    ix2 = torch.minimum(ax2,bx2); iy2=torch.minimum(ay2,by2)
                    iw = (ix2-ix1).clamp(min=0); ih=(iy2-iy1).clamp(min=0)
                    inter = iw*ih
                    pa=(ax2-ax1).clamp(min=0)*(ay2-ay1).clamp(min=0)
                    pb=(bx2-bx1).clamp(min=0)*(by2-by1).clamp(min=0)
                    union=pa+pb-inter
                    return (inter/union.clamp(min=1e-9)).detach()
                ious = _iou_cxcywh(chosen, gt)
                labels[matched_pred] = ious.clamp(0.0, 1.0)
            else:
                labels[matched_pred] = 1.0
            matched_total += len(matched_pred)
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        p_t = p * labels + (1 - p) * (1 - labels)
        alpha_t = focal_alpha * labels + (1 - focal_alpha) * (1 - labels)
        obj_losses.append((alpha_t * (1 - p_t) ** focal_gamma * ce).mean())

        if matched_pred:
            chosen = pred_boxes[matched_pred]
            gt = target[matched_gt]
            box_losses.append(F.l1_loss(chosen, gt, reduction="mean"))
            giou_losses.append((1.0 - _giou(chosen, gt)).mean())

    device = objectness_logits.device
    zero = torch.zeros((), device=device)
    obj = torch.stack(obj_losses).mean()
    l1_term = torch.stack(box_losses).mean() if box_losses else zero
    giou_term = torch.stack(giou_losses).mean() if giou_losses else zero
    total = obj + w_l1 * l1_term + w_giou * giou_term
    n_queries = objectness_logits.shape[0] * objectness_logits.shape[1]
    return {
        "total": total,
        "objectness": obj,
        "l1": l1_term,
        "giou": giou_term,
        "matched": matched_total,
        "queries": n_queries,
    }


@dataclass(frozen=True)
class TrainingGate:
    h0_signed: bool
    h4_seal_confirmed: bool
    mask_rule_frozen: bool

    def refusal(self) -> str | None:
        missing = [
            name
            for name, ok in (
                ("H-0 owner signature", self.h0_signed),
                ("H-4 confirmed seal", self.h4_seal_confirmed),
                ("frozen mask-bbox rule", self.mask_rule_frozen),
            )
            if not ok
        ]
        return None if not missing else "training gate closed: " + ", ".join(missing)


def assert_training_gate(gate: TrainingGate) -> None:
    """Raise before any optimizer step if the D-10 gate is not satisfied."""

    refusal = gate.refusal()
    if refusal:
        raise SupervisionUnavailable(refusal)


def fit_validation_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    partitions: Iterable[Mapping[str, Any]],
    *,
    sequence_ids: Sequence[str] | None = None,
    calibration_sequence_ids: Iterable[str] | None = None,
) -> float:
    """Fit one temperature on validation frames only; refuse anything else.

    ``partitions`` is an iterable of frame records. This function refuses to run
    if any record is tagged with a partition other than ``validation``; it never
    reads a confirmatory record.

    When ``calibration_sequence_ids`` is supplied, ``sequence_ids`` must also be
    supplied (one entry per frame) and every frame's sequence must be in that
    set. Pilot, training, holdout or any other (unexpected) sequence is refused
    fail-closed. This replaces the old generic ``split == "validation"`` filter
    which conflated calibration and pilot populations (G5 calibration repair).
    """

    tags = {str(record.get("partition")) for record in partitions}
    if tags != {"validation"}:
        raise SupervisionUnavailable(
            f"calibration is validation-partition-only; refused partitions {sorted(tags)}"
        )
    if calibration_sequence_ids is not None:
        if sequence_ids is None:
            raise SupervisionUnavailable(
                "calibration_sequence_ids supplied but no per-frame sequence_ids; "
                "refusing to calibrate on an unverifiable population"
            )
        allowed = {str(s) for s in calibration_sequence_ids}
        ids = [str(s) for s in sequence_ids]
        if len(ids) != len(list(logits)):
            raise SupervisionUnavailable(
                "per-frame sequence_ids must align with logits"
            )
        unexpected = sorted({s for s in ids if s not in allowed})
        if unexpected:
            raise SupervisionUnavailable(
                "calibration refused: frames from non-calibration sequences present: "
                + ", ".join(unexpected)
            )
        if not ids:
            raise SupervisionUnavailable("calibration population is empty")
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty and aligned")
    logit_tensor = torch.tensor(list(logits), dtype=torch.float64)
    label_tensor = torch.tensor(list(labels), dtype=torch.float64)
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    # max_iter=50 is insufficient for this problem (loss still falling at T~7.3);
    # 200 iterations converge to the temperature optimum (T~10.08). See G5 Task 4.
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            logit_tensor / torch.exp(log_temperature), label_tensor
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).item())


__all__ = [
    "QUERIES",
    "TOKENS",
    "QueryDetectorHead",
    "TrainingGate",
    "assert_training_gate",
    "fit_validation_temperature",
    "l_det",
]
