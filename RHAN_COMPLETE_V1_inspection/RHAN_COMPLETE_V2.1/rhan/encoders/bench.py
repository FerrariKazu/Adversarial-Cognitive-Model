"""WP08 S13 library bench: report-only comparison of encoders' features through a simple linear head.

Never changes the default encoder or any run identity.  Numbers are measurements on the supplied ViewData
fixture; no claim that any encoder is better in general.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.seed import derive_seed
from ..perception import fit_linear_probe
from ..reliability.metrics import auroc, nll_per_item, softmax
from .adapters import EncoderAdapter


def _split_rows(vd, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic per-class train/dev row split; separate sequences per row are not available here."""
    y = np.asarray(vd.labels, int)
    rng = np.random.default_rng(derive_seed("w8-bench-split", seed))
    tr, dv = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        if len(idx) == 1:
            tr.extend(idx.tolist())
            continue
        cut = max(1, int(round(0.6 * len(idx))))
        cut = min(cut, len(idx) - 1)
        tr.extend(idx[:cut].tolist())
        dv.extend(idx[cut:].tolist())
    if not dv:
        dv = tr[-1:]
        tr = tr[:-1] or dv
    return np.array(tr, int), np.array(dv, int)


def benchmark_encoders(encoders: Sequence[Tuple[str, EncoderAdapter]], datasets: Mapping[str, Any], *,
                       seed: int, n_boot: int = 300, train_cfg=None, timings: Optional[Mapping[str, float]] = None,
                       run_openset: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {"encoders": {}, "comparison": {}, "notes": [
        "REPORT-ONLY: the bench never changes DataConfig.encoder or any default",
        "linear probe on frozen features; no fine-tuning; no claim transfers beyond the supplied data",
    ]}
    for name, adapter in encoders:
        entry = datasets[name]
        if isinstance(entry, Mapping):
            id_vd, ood_vd = entry["id_viewdata"], entry.get("ood_viewdata")
        else:
            id_vd, ood_vd = entry[0], entry[1] if len(entry) > 1 else None
        tr, dv = _split_rows(id_vd, seed)
        C = int(id_vd.classes.n)
        probe = fit_linear_probe(id_vd.cls[tr], id_vd.labels[tr], C, l2=1e-2)
        logits = probe.logits(id_vd.cls[dv])
        probs = softmax(logits)
        acc = float((logits.argmax(1) == id_vd.labels[dv]).mean())
        nll = float(nll_per_item(probs, id_vd.labels[dv]).mean())
        rec: Dict[str, Any] = {
            "encoder_id": getattr(adapter, "encoder_id", name),
            "patch_size": int(getattr(adapter, "patch", 0)),
            "image_size": int(getattr(adapter, "image_size", 0)),
            "extraction_seconds_per_1000": None if timings is None else float(timings.get(name, float("nan"))) if name in timings else None,
            "cache_bytes_per_row": float((id_vd.cls.nbytes + id_vd.pmean.nbytes) / max(len(id_vd), 1)),
            "s1_dev_accuracy": acc,
            "s1_dev_nll": nll,
            "n_train_rows": int(len(tr)), "n_dev_rows": int(len(dv)),
        }
        if run_openset and ood_vd is not None:
            # simple max-probability confidence AUROC baseline (higher = more likely novel); report-only
            score_known = -probs.max(1)
            p_o = softmax(probe.logits(ood_vd.cls))
            score_ood = -p_o.max(1)
            rec["openset_auroc"] = float(auroc(np.r_[score_known, score_ood], np.r_[np.zeros(len(score_known)), np.ones(len(score_ood))]))
            rec["openset_scorer"] = "negative max softmax probability (simple baseline)"
        out["encoders"][name] = rec
    accs = {n: r["s1_dev_accuracy"] for n, r in out["encoders"].items()}
    out["comparison"] = {"s1_dev_accuracy": accs,
                         "best_by_s1_dev_accuracy": max(accs, key=accs.get) if accs else None}
    return out
