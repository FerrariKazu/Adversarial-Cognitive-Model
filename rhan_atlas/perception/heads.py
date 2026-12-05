"""Typed measurement heads for Wave 3.

The heads produce measurements only.  Objectness is a detection logit and is not
converted into an existence probability anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

TYPED_HEADS_VERSION = "typed-heads-v1"


@dataclass(frozen=True)
class HeadOutputs:
    objectness_logits: torch.Tensor
    box_mean: torch.Tensor
    box_log_variance: torch.Tensor
    mask_logits: torch.Tensor
    category_logits: torch.Tensor
    color_logits: torch.Tensor
    visibility_logits: torch.Tensor
    geometry_log_variance: torch.Tensor
    object_tokens: torch.Tensor
    head_version: str

    def __post_init__(self) -> None:
        batch, queries = self.objectness_logits.shape
        if self.object_tokens.shape != (batch, queries, 256):
            raise ValueError("object_tokens must have shape (B, Q, 256)")
        if self.box_mean.shape != (batch, queries, 4):
            raise ValueError("box_mean must have shape (B, Q, 4)")
        if self.box_log_variance.shape != (batch, queries, 4):
            raise ValueError("box_log_variance must have shape (B, Q, 4)")
        if bool((self.box_mean[..., 2:] <= 0).any()):
            raise ValueError("box width and height must be positive")
        if self.mask_logits.ndim != 4 or self.mask_logits.shape[:2] != (batch, queries):
            raise ValueError("mask_logits must have shape (B, Q, H/4, W/4)")
        if self.category_logits.shape[:2] != (batch, queries):
            raise ValueError("category_logits must have shape (B, Q, C+1)")
        if self.color_logits.shape[:2] != (batch, queries):
            raise ValueError("color_logits must have shape (B, Q, K+1)")
        if self.visibility_logits.shape != (batch, queries, 4):
            raise ValueError("visibility_logits must have shape (B, Q, 4)")
        if self.geometry_log_variance.shape != (batch, queries, 4):
            raise ValueError("geometry_log_variance must have shape (B, Q, 4)")

    @property
    def objectness_probabilities(self) -> torch.Tensor:
        return torch.sigmoid(self.objectness_logits)

    @property
    def mask_probabilities(self) -> torch.Tensor:
        return torch.sigmoid(self.mask_logits)

    @property
    def category_probabilities(self) -> torch.Tensor:
        return torch.softmax(self.category_logits, dim=-1)

    @property
    def color_probabilities(self) -> torch.Tensor:
        return torch.softmax(self.color_logits, dim=-1)

    @property
    def visibility_probabilities(self) -> torch.Tensor:
        return torch.softmax(self.visibility_logits, dim=-1)


class TypedHeads(nn.Module):
    """Objectness, box, mask, category, color, visibility, and geometry heads."""

    def __init__(
        self,
        *,
        object_dim: int = 256,
        num_categories: int = 5,
        num_colors: int = 11,
        mask_size: tuple[int, int] = (130, 130),
        version: str = TYPED_HEADS_VERSION,
    ) -> None:
        super().__init__()
        if object_dim != 256:
            raise ValueError("the accepted object representation width is 256")
        if num_categories < 2 or num_colors < 2:
            raise ValueError("category and color vocabularies need at least two states")
        if min(mask_size) < 1:
            raise ValueError("mask_size must be positive")
        self.object_dim = object_dim
        self.num_categories = num_categories
        self.num_colors = num_colors
        self.mask_size = mask_size
        self.version = version
        self.objectness = nn.Linear(object_dim, 1)
        self.box = nn.Linear(object_dim, 4)
        self.box_log_variance = nn.Linear(object_dim, 4)
        self.mask = nn.Linear(object_dim, mask_size[0] * mask_size[1])
        self.category = nn.Linear(object_dim, num_categories)
        self.color = nn.Linear(object_dim, num_colors)
        self.visibility = nn.Linear(object_dim, 4)
        self.geometry_log_variance = nn.Linear(object_dim, 4)

    def forward(self, object_tokens: torch.Tensor) -> HeadOutputs:
        if object_tokens.ndim != 3 or object_tokens.shape[-1] != self.object_dim:
            raise ValueError("object_tokens must have shape (B, Q, 256)")
        batch, queries, _ = object_tokens.shape
        raw_box = self.box(object_tokens)
        # Center and size are bounded image-plane parameters.  They remain a
        # measurement; no validity or existence decision is made here.
        box_mean = torch.cat(
            [torch.sigmoid(raw_box[..., :2]), torch.sigmoid(raw_box[..., 2:])], dim=-1
        )
        mask = self.mask(object_tokens).view(
            batch, queries, self.mask_size[0], self.mask_size[1]
        )
        return HeadOutputs(
            objectness_logits=self.objectness(object_tokens).squeeze(-1),
            box_mean=box_mean,
            box_log_variance=self.box_log_variance(object_tokens).clamp(-20.0, 20.0),
            mask_logits=mask,
            category_logits=self.category(object_tokens),
            color_logits=self.color(object_tokens),
            visibility_logits=self.visibility(object_tokens),
            geometry_log_variance=self.geometry_log_variance(object_tokens).clamp(-20.0, 20.0),
            object_tokens=object_tokens,
            head_version=self.version,
        )


def categorical_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Negative log likelihood used only by calibration/training helpers."""

    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
