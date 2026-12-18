"""W1 representation comparison harness (the 'compare before you commit' requirement).

Arms (same frozen patch tokens, same probe, same sequence-disjoint split, same metric):
  global_cls       CLS token (what Stage 0A-style pipelines use)
  global_mean      mean of all patch tokens
  roi_box          mean of patches inside the PREDICTED box
  mask_predicted   mask-pooled with the PREDICTED mask (production path)
  mask_oracle      mask-pooled with GROUND-TRUTH masks — ORACLE ABLATION, an upper bound, never production
Metrics: frame accuracy and NLL with sequence-cluster bootstrap CIs, and the paired difference against global_cls.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ..datasets.synthetic import SyntheticMV
from ..evaluation.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from ..perception.probe import fit_linear_probe
from .mask_head import PatchMaskHead
from .masks import PredictedMaskProvider
from .pooling import box_from_mask, mask_pool, roi_pool


def _softmax_nll(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    return lse - z[np.arange(len(y)), y]


def build_arms(ds: SyntheticMV, mask_head: Optional[PatchMaskHead]) -> Dict[str, np.ndarray]:
    P = torch.from_numpy(ds.patches)
    arms = {"global_cls": ds.cls, "global_mean": ds.pmean}
    if mask_head is not None:
        pm = PredictedMaskProvider(mask_head)(P, ds.side)
        arms["mask_predicted"] = mask_pool(P, pm)[0].numpy()
        pb, _ = box_from_mask(pm, ds.side)
        arms["roi_box"] = roi_pool(P, pb, ds.side).numpy()
    if getattr(ds, "mask", None) is not None:      # the oracle arm exists only where ground-truth masks do (an ablation, never production)
        arms["mask_oracle"] = mask_pool(P, torch.from_numpy(ds.mask.reshape(len(ds), -1)))[0].numpy()
    return arms


def compare_representations(ds: SyntheticMV, train_idx: np.ndarray, test_idx: np.ndarray, mask_head: Optional[PatchMaskHead],
                            l2: float = 1e-1, n_boot: int = 1000, seed: int = 0) -> Dict[str, Dict]:
    arms = build_arms(ds, mask_head)
    y = ds.labels
    seqs = np.array(ds.seq_ids)
    assert not (set(seqs[train_idx]) & set(seqs[test_idx])), "train/test sequences must be disjoint"
    C = len(ds.classes.names)
    res, correct = {}, {}
    for name, X in arms.items():
        probe = fit_linear_probe(X[train_idx], y[train_idx], C, l2=l2)
        lg = probe.logits(X[test_idx])
        ok = (lg.argmax(1) == y[test_idx]).astype(float)
        correct[name] = ok
        res[name] = {"accuracy": cluster_bootstrap_ci(ok, seqs[test_idx], n_boot=n_boot, seed=seed).to_dict(),
                     "nll": cluster_bootstrap_ci(_softmax_nll(lg, y[test_idx]), seqs[test_idx], n_boot=n_boot, seed=seed).to_dict(),
                     "mask_source": {"mask_oracle": "GROUND_TRUTH_ORACLE", "mask_predicted": "PREDICTED", "roi_box": "PREDICTED"}.get(name, "NONE"),
                     "production_allowed": name != "mask_oracle"}
    for name in arms:
        if name != "global_cls":
            res[name]["acc_diff_vs_global_cls"] = paired_cluster_bootstrap_diff(correct[name], correct["global_cls"], seqs[test_idx],
                                                                                n_boot=n_boot, seed=seed).to_dict()
    if "mask_oracle" in arms and "mask_predicted" in arms:
        # accuracy LOST by using predicted instead of ground-truth masks (positive = the oracle is better); the oracle stays an ablation
        res["mask_predicted"]["acc_gap_to_oracle"] = paired_cluster_bootstrap_diff(correct["mask_oracle"], correct["mask_predicted"], seqs[test_idx],
                                                                                   n_boot=n_boot, seed=seed).to_dict()
    return res
