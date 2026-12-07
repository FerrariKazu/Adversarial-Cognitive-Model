"""Mask providers and the training-vs-inference separation guard.

Four roles are kept apart (the central W1 leakage requirement):

* training supervision  — GT masks used as targets while fitting the mask head / slot supervision
* predicted representation — masks produced by a learned head at inference (MaskSource.PREDICTED)
* GT evaluation reference  — GT masks used to *score* predicted masks (never to compute features)
* oracle ablation           — GT masks used as the mask itself (MaskSource.GROUND_TRUTH_ORACLE)

``OracleMaskProvider`` can only be put into a pipeline built with ``oracle_ablation=True``; everything
derived from it is stamped ``mask_source=GROUND_TRUTH_ORACLE`` in the evidence metadata, which production
ledgers and the integrator refuse.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np
import torch

from ..core.errors import LeakageError
from ..core.provenance import MaskSource


class MaskProvider(Protocol):
    source: MaskSource

    def __call__(self, patches: torch.Tensor, side: int, index: Optional[np.ndarray] = None) -> torch.Tensor:
        """patches (B,P,D) -> mask probabilities (B,P) in [0,1]."""


class PredictedMaskProvider:
    source = MaskSource.PREDICTED

    def __init__(self, head: torch.nn.Module, threshold: Optional[float] = None):
        self.head, self.threshold = head, threshold

    @torch.no_grad()
    def __call__(self, patches, side, index=None):
        self.head.eval()
        p = torch.sigmoid(self.head(patches))
        return (p > self.threshold).float() if self.threshold is not None else p


class OracleMaskProvider:
    """Returns dataset ground-truth masks. For oracle ablations ONLY."""

    source = MaskSource.GROUND_TRUTH_ORACLE

    def __init__(self, gt_masks: np.ndarray):
        self.gt = torch.from_numpy(np.asarray(gt_masks, np.float32)).reshape(len(gt_masks), -1)

    def __call__(self, patches, side, index=None):
        if index is None:
            raise ValueError("oracle provider needs the dataset indices of the batch")
        return self.gt[torch.as_tensor(index)]


class FullImageMaskProvider:
    """No-mask baseline: the whole image is 'the object' (equals global mean pooling)."""

    source = MaskSource.NONE

    def __call__(self, patches, side, index=None):
        return torch.ones(patches.shape[0], patches.shape[1], device=patches.device)


def assert_production_safe(provider: MaskProvider, oracle_ablation: bool) -> None:
    if provider.source == MaskSource.GROUND_TRUTH_ORACLE and not oracle_ablation:
        raise LeakageError("ground-truth masks cannot be used as inference masks outside an explicit oracle ablation")
