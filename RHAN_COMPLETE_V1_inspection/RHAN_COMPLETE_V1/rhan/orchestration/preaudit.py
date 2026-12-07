"""``audit-data``: the data audit that needs no encoder and no GPU.

It answers, before any extraction time is spent: does the data have the layout the pipeline expects, is every sequence long enough to be multi-view
data, what will the sequence-level partition look like (class coverage per split, the partition hash that S0 will record), and what do the data-rights
records say about uploading anything derived from it.  The partition hash computed here equals the one stage S0 records for the same configuration
(same sequences, same salt, same function), which a test pins.

It reads sequence ids, labels and frame counts only: no pixel is decoded and no feature is computed.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.errors import DataAuditError
from ..core.provenance import SplitRole
from ..datasets import make_multiview_dataset, stratified_partition
from ..datasets.splits import check_disjoint, partition_hash
from ..datasets.viewdata import ViewData
from ..encoders.feature_store import FeatureStoreReader
from ..storage.base import UploadPolicy
from .configs import DataConfig
from .stage_data import ROLE_ORDER, _items_for, fractions_of


def _sequences(cfg: DataConfig, workdir: Path) -> Dict[str, Any]:
    """-> {"seq_class": {seq: class name}, "frames": {seq: n}, "dataset_id", "info", "class_names"}"""
    if cfg.kind == "synthetic":
        vd = ViewData.from_synthetic(make_multiview_dataset(n_classes=cfg.n_classes, seqs_per_class=cfg.seqs_per_class, frames=cfg.frames, dim=cfg.dim, side=cfg.side,
                                                            seed=cfg.data_seed, class_sep=cfg.synthetic_class_sep, noise_sigma=cfg.synthetic_noise))
        return {"seq_class": vd.sequence_classes(), "frames": {s: len(i) for s, i in vd.seq_index.items()}, "dataset_id": "synthetic", "info": {},
                "class_names": list(vd.classes.names)}
    if cfg.kind == "feature_store":
        if not cfg.cache_root:
            raise DataAuditError("kind=feature_store needs cache_root")
        try:
            rd = FeatureStoreReader(cfg.cache_root, cfg.store_name, verify=True)
        except (OSError, ValueError, KeyError) as e:                                         # no store, a torn store, a store whose files do not match its hashes
            raise DataAuditError(f"the feature store {cfg.store_name!r} under {cfg.cache_root} is not usable: {type(e).__name__}: {e}") from e
        names = list(cfg.class_names)
        seq_class: Dict[str, str] = {}
        frames: Dict[str, int] = {}
        for m in rd.all_metas():
            if m.get("label") is None:
                raise DataAuditError("some stored rows have no label")
            seq_class[m["sequence_id"]] = names[int(m["label"])]
            frames[m["sequence_id"]] = frames.get(m["sequence_id"], 0) + 1
        return {"seq_class": seq_class, "frames": frames, "dataset_id": "feature-store", "info": {"encoder_id": rd.encoder_id, "preprocess_id": rd.preprocess_id,
                                                                                                    "n_shards": len(rd.shards)}, "class_names": names}
    items, _root, names, info = _items_for(SimpleNamespace(dir=workdir), cfg)
    seq_class, frames = {}, {}
    for it in items:
        seq_class[it.sequence_id] = names[int(it.label)]                                  # type: ignore[arg-type]
        frames[it.sequence_id] = frames.get(it.sequence_id, 0) + 1
    return {"seq_class": seq_class, "frames": frames, "dataset_id": info.get("dataset_id", cfg.kind), "info": info, "class_names": list(names)}


def preaudit(cfg: DataConfig, workdir: Optional[Path] = None) -> Dict[str, Any]:
    issues: List[str] = []
    warns: List[str] = []
    with tempfile.TemporaryDirectory(prefix="rhan_preaudit_") as td:
        src = _sequences(cfg, Path(workdir) if workdir else Path(td))
    seq_class, frames, names = src["seq_class"], src["frames"], src["class_names"]
    if len(names) < 2:
        issues.append(f"only {len(names)} class(es): classification needs at least 2")
    short = sorted(s for s, n in frames.items() if n < 2)
    if short:
        issues.append(f"{len(short)} sequence(s) have a single view (multi-view data needs >= 2), e.g. {short[:3]}")
    few = sorted(s for s, n in frames.items() if 2 <= n < 4)
    if few:
        warns.append(f"{len(few)} sequence(s) have fewer than 4 views: they are usable for fitting but not for the active-perception evaluation")
    if src["info"].get("co3d_audit"):
        a = src["info"]["co3d_audit"]
        issues += [f"co3d: {i}" for i in a.get("issues", [])]
        warns += [f"co3d: {w}" for w in a.get("warnings", [])]
    parts = stratified_partition(seq_class, cfg.split_salt, fractions_of(cfg))
    try:
        check_disjoint(parts)
    except Exception as e:  # noqa: BLE001
        issues.append(f"partition not sequence-disjoint: {e}")
    cov: Dict[str, Dict[str, int]] = {}
    for r in ROLE_ORDER:
        cnt = {n: 0 for n in names}
        for s in parts[r]:
            cnt[seq_class[s]] += 1
        cov[r.value] = cnt
        if not parts[r]:
            issues.append(f"split {r.value} would be empty")
        elif r == SplitRole.TRAIN and min(cnt.values()) == 0:
            issues.append("some class would have no TRAIN sequence")
        elif min(cnt.values()) == 0:
            warns.append(f"split {r.value} would lack sequences of {sum(v == 0 for v in cnt.values())} class(es)")
    pol = UploadPolicy.default()
    rights = pol.rights.get(src["dataset_id"])
    rows = {r.value: int(sum(frames[s] for s in parts[r])) for r in ROLE_ORDER}
    return {"passed": not issues, "issues": issues, "warnings": warns, "kind": cfg.kind, "dataset_id": src["dataset_id"],
            "stats": {"n_images": int(sum(frames.values())), "n_sequences": len(seq_class), "n_classes": len(names), "frames_per_sequence": {
                "min": int(min(frames.values())) if frames else 0, "median": float(np.median(list(frames.values()))) if frames else 0.0,
                "max": int(max(frames.values())) if frames else 0}, "sequences_per_split": {r.value: len(parts[r]) for r in ROLE_ORDER}, "images_per_split": rows},
            "class_coverage": cov, "partition_hash": partition_hash(parts), "split": {"unit": "sequence", "salt": cfg.split_salt, "fractions": {
                r.value: f for r, f in fractions_of(cfg).items()}},
            "rights": {"dataset_id": src["dataset_id"], "licence": None if rights is None else rights.licence,
                       "derived_upload_reviewed": None if rights is None else rights.allow_derived_upload,
                       "raw_images_uploaded": False, "note": "derived-artifact uploads are refused until the licence has been reviewed (LICENSE_AND_DATA_RIGHTS.md)"},
            "source": {k: v for k, v in src["info"].items() if k != "co3d_audit"}}
