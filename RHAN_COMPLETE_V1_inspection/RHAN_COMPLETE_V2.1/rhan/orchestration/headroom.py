"""Headroom probe (D-036): how hard does a view-degradation level make a single view, and does fusing a few views recover accuracy?

For each level of a FIXED ladder the probe extracts features of a small, sequence-disjoint sample, fits a multinomial logistic probe on the first half of
the sequences and measures, on the second half, single-view accuracy and the accuracy of averaging the log-probabilities of the first ``k_fuse`` views.
Level selection is a pre-registered rule applied to these two numbers only (no downstream stage is looked at):

    choose the first level, in ladder order, with   single_view_accuracy <= SINGLE_MAX   and   fused - single >= FUSION_GAIN_MIN ;
    if none qualifies, the strongest level (and the report says so).

This chooses the BENCHMARK difficulty, not a model; the probe is the same for every level and uses no labels of the sealed TEST partition."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from ..datasets import CO3DAdapter
from ..encoders.degrade import DegradationSpec
from ..encoders.extract import extract_features
from ..encoders.feature_store import FeatureStoreReader
from .configs import DataConfig
from .stage_data import make_adapter, resolve_device

SINGLE_MAX = 0.80
FUSION_GAIN_MIN = 0.05
K_FUSE = 4
LADDER: Dict[str, DegradationSpec] = {
    "clean": DegradationSpec(),
    "mild": DegradationSpec(("occlusion", "blur", "lowres"), 0.6, (0.2, 0.4), 1.5, 3),
    "medium": DegradationSpec(("occlusion", "blur", "lowres"), 0.8, (0.3, 0.6), 2.5, 4),
    "strong": DegradationSpec(("occlusion", "blur", "lowres"), 1.0, (0.4, 0.7), 4.0, 6),
}


def _softmax_lr(X: np.ndarray, y: np.ndarray, k: int, l2: float = 1e-2):
    n, d = X.shape
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd

    def f(w):
        W = w[:d * k].reshape(d, k)
        b = w[d * k:]
        lg = Z @ W + b
        lg -= lg.max(1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        p = np.exp(lp)
        loss = -lp[np.arange(n), y].mean() + 0.5 * l2 * (W ** 2).sum()
        g = p
        g[np.arange(n), y] -= 1
        g /= n
        return loss, np.concatenate([(Z.T @ g + l2 * W).ravel(), g.sum(0)])

    r = minimize(f, np.zeros(d * k + k), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    W, b = r.x[:d * k].reshape(d, k), r.x[d * k:]

    def logp(Xn):
        lg = ((Xn - mu) / sd) @ W + b
        lg -= lg.max(1, keepdims=True)
        return lg - np.log(np.exp(lg).sum(1, keepdims=True))
    return logp


def probe_level(items, root, cfg: DataConfig, spec: DegradationSpec, k_classes: int, workdir: Path, device: str, batch: int = 32) -> Dict[str, Any]:
    ad = make_adapter(cfg)
    extract_features(items, root, ad, workdir, name="probe", device=device, batch_size=batch, shard_rows=512, grid=0, degrade=spec)
    rd = FeatureStoreReader(workdir, "probe", verify=False)
    X = rd.all("cls").astype(np.float64)
    metas = rd.all_metas()
    y = np.array([int(m["label"]) for m in metas])
    seq = np.array([m["sequence_id"] for m in metas])
    frame = np.array([int(m["frame_id"]) for m in metas])
    seqs = sorted(set(seq))
    tr_seq = {s for s in seqs if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0}
    tr = np.array([s in tr_seq for s in seq])
    logp = _softmax_lr(X[tr], y[tr], k_classes)
    te = ~tr
    lp = logp(X[te])
    single = float((lp.argmax(1) == y[te]).mean())
    fused_ok, n_seq = 0, 0
    for s in sorted(set(seq[te])):
        idx = np.nonzero((seq == s) & te)[0]
        idx = idx[np.argsort(frame[idx])][:K_FUSE]
        pos = np.searchsorted(np.nonzero(te)[0], idx)
        fused_ok += int(lp[pos].sum(0).argmax() == y[idx[0]])
        n_seq += 1
    return {"level_identity": spec.identity() or "clean", "n_train_rows": int(tr.sum()), "n_test_rows": int(te.sum()), "n_test_sequences": n_seq,
            "single_view_accuracy": single, "fused_accuracy": fused_ok / max(n_seq, 1), "k_fuse": K_FUSE,
            "fusion_gain": fused_ok / max(n_seq, 1) - single}


def choose_level(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    for name in LADDER:
        r = results.get(name)
        if name == "clean" or r is None:
            continue
        if r["single_view_accuracy"] <= SINGLE_MAX and r["fusion_gain"] >= FUSION_GAIN_MIN:
            return {"chosen": name, "rule": f"first level with single <= {SINGLE_MAX} and fused - single >= {FUSION_GAIN_MIN}", "met": True}
    return {"chosen": "strong", "rule": "no level met the rule: the strongest level is reported, and the headroom claim is NOT supported", "met": False}


def run_probe(data_root: str, categories: Sequence[str], *, sequences_per_category: int = 24, per_sequence: int = 8, levels: Optional[Sequence[str]] = None,
              encoder: str = "dinov2-b14", weights_file: str = "", weights_sha256: str = "", image_size: int = 224, device: str = "auto",
              scope: str = "development", work: Optional[str] = None) -> Dict[str, Any]:
    cfg = DataConfig(kind="co3d", scope=scope, encoder=encoder, encoder_weights_file=weights_file, encoder_weights_sha256=weights_sha256,
                     encoder_image_size=image_size, data_root=data_root)
    dev = resolve_device(cfg) if device == "auto" else device
    ad = CO3DAdapter(data_root, list(categories))
    cats = sorted(categories)
    index = {c: i for i, c in enumerate(cats)}
    items = []
    for c in cats:
        fr = ad.frames(c)
        keep = set(sorted({f.sequence for f in fr})[:sequences_per_category])
        items += ad.image_items(ad.subsample([f for f in fr if f.sequence in keep], per_sequence), index)
    out: Dict[str, Any] = {"categories": cats, "sequences_per_category": sequences_per_category, "per_sequence": per_sequence, "levels": {}}
    base = Path(work) if work else Path(tempfile.mkdtemp(prefix="headroom_"))
    for name in (levels or list(LADDER)):
        out["levels"][name] = probe_level(items, Path(data_root), cfg, LADDER[name], len(cats), base / name, dev)
        out["levels"][name]["parameters"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in LADDER[name].__dict__.items()}
    out["selection"] = choose_level(out["levels"])
    out["reading"] = ("benchmark difficulty only: a probe on frozen features, sequence-disjoint halves of a small sample; it says how hard a single view is "
                      "and how much a few views recover, not how good any RHAN stage is")
    return out
