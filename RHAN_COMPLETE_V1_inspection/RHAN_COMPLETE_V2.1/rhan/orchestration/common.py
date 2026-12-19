"""Helpers shared by the stage runners: loading the S0 products, role indices, feature selection, small statistics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..core.errors import StageBlocked
from ..core.provenance import SplitRole
from ..core.seed import derive_seed
from ..datasets.splits import check_disjoint, indices_for, partition_hash
from ..datasets.viewdata import ViewData
from ..evaluation.stats import CI, cluster_bootstrap_ci
from .context import StageContext

Parts = Dict[SplitRole, List[str]]


def load_data(ctx: StageContext) -> Tuple[ViewData, Parts]:
    """The S0 products: the multi-view dataset (hash-verified on load) and the sequence-level partition."""
    d = ctx.upstream_dir("S0")
    vd = ViewData.load(d / "viewdata")
    parts = load_parts(d / "splits.json")
    return vd, parts


def load_parts(path: Path) -> Parts:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    parts = {SplitRole(k): list(v) for k, v in raw["roles"].items()}
    check_disjoint(parts)
    if partition_hash(parts) != raw["partition_hash"]:
        raise StageBlocked("splits.json does not match its recorded partition hash (edited after S0?)")
    return parts


def role_indices(vd: ViewData, parts: Parts) -> Dict[SplitRole, np.ndarray]:
    return {r: indices_for(vd.seq_ids, parts, r) for r in SplitRole}


def select_features(vd: ViewData, which: str) -> np.ndarray:
    if which == "cls":
        return vd.cls
    if which == "pmean":
        return vd.pmean
    if which == "cls_pmean":
        return np.concatenate([vd.cls, vd.pmean], 1)
    raise ValueError(which)


def clusters_of(vd: ViewData, idx: np.ndarray) -> np.ndarray:
    return np.array(vd.seq_ids)[idx]


def accuracy_ci(logits: np.ndarray, y: np.ndarray, clusters: Sequence, n_boot: int, seed: int) -> CI:
    return cluster_bootstrap_ci((np.asarray(logits).argmax(1) == np.asarray(y)).astype(float), clusters, n_boot=n_boot, seed=seed)


def half_of(seq_id: str, tag: str) -> int:
    """Deterministic 0/1 assignment of a SEQUENCE (never a row) to one of two disjoint halves of a split."""
    return int(derive_seed("rhan-half", tag, seq_id) % 2)


def split_halves(vd: ViewData, idx: np.ndarray, tag: str) -> Tuple[np.ndarray, np.ndarray]:
    h = np.array([half_of(vd.seq_ids[i], tag) for i in idx])
    return idx[h == 0], idx[h == 1]


def ci_dict(ci: CI) -> Dict[str, float]:
    return ci.to_dict()


def logits_path(which: str) -> Tuple[str, str]:
    """(stage id, relative path) of the per-row logits produced by S1 (global head) or S2 (object head)."""
    return ("S1", "logits_all.npy") if which == "S1" else ("S2", "logits_obj.npy")


def load_logits(ctx: StageContext, which: str) -> np.ndarray:
    sid, rel = logits_path(which)
    return ctx.load_npy(sid, rel)


def class_names_of(vd: ViewData) -> Tuple[str, ...]:
    return tuple(vd.classes.names)


def jsonable_ci_table(d: Mapping[str, CI]) -> Dict[str, Dict[str, float]]:
    return {k: v.to_dict() for k, v in d.items()}


def cluster_bootstrap_stat(fn, arrays: Sequence[np.ndarray], clusters: Sequence, n_boot: int = 500, seed: int = 0, level: float = 0.95) -> CI:
    """CI of a NON-mean statistic ``fn(*arrays)`` (AUROC, ratio estimators...) by resampling whole clusters (sequences) with replacement."""
    arrays = [np.asarray(a) for a in arrays]
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(uniq))]
    est = float(fn(*arrays))
    rng = np.random.default_rng(derive_seed("cluster-boot-stat", seed))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        ix = np.concatenate([groups[k] for k in pick])
        v = fn(*[a[ix] for a in arrays])
        if np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return CI(est, float("nan"), float("nan"), len(groups), level)
    a = (1 - level) / 2
    return CI(est, float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), len(groups), level)


def stage_config_of(ctx: StageContext, stage_id: str) -> dict:
    """The resolved config an upstream stage ran with (read from its stage_config.json)."""
    return json.loads((ctx.upstream_dir(stage_id) / "stage_config.json").read_text(encoding="utf-8"))
