"""S0 - data, frozen-encoder features, sequence-level splits and the G0 data audit.

Routes (``DataConfig.kind``):

* ``synthetic``     generated patch-level fixture (CPU smoke; carries no scientific weight)
* ``png``           a ``<root>/<class>/<sequence>/<frame>.png`` tree (or a generated tiny tree) -> resumable extraction with the encoder
* ``co3d``          CO3D v2 layout (``data_root`` supplied by the user; never downloaded here) -> audit -> resumable extraction
* ``feature_store`` a feature store written earlier (e.g. a Kaggle dataset of cached DINOv2 features) -> no image access at all

Outputs: ``viewdata/`` (the consolidated multi-view dataset), ``splits.json`` (sequence-level partition + hash), ``audit.json``.
A failed audit makes the stage BLOCKED, so no later stage can consume unaudited data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.errors import ConfigError, DataAuditError
from ..core.hashing import atomic_write_text, merkle_root, sha256_obj
from ..core.provenance import SplitRole
from ..datasets import (CO3DAdapter, ClassTreeAdapter, ViewData, audit_co3d, make_multiview_dataset, stratified_partition, write_png_dataset)
from ..datasets.splits import check_disjoint, partition_hash
from ..datasets.viewdata import load_mask_grids, write_mask_grids
from ..encoders.adapters import EncoderAdapter, EncoderConfig, RandomProjectionAdapter, build_encoder
from ..encoders.extract import ImageItem, extract_features, extract_features_parallel
from ..encoders.feature_store import FeatureStoreReader
from ..storage.base import UploadPolicy, UploadRefused
from ..training.spawn import resolve_procs
from .configs import DataConfig
from .context import StageContext, StageOutcome, StageStatus

ROLE_ORDER = (SplitRole.TRAIN, SplitRole.DEV, SplitRole.CALIB, SplitRole.TEST)


def fractions_of(cfg: DataConfig) -> Dict[SplitRole, float]:
    return {SplitRole.TRAIN: cfg.frac_train, SplitRole.DEV: cfg.frac_dev, SplitRole.CALIB: cfg.frac_calib, SplitRole.TEST: cfg.frac_test}


def make_adapter(cfg: DataConfig) -> EncoderAdapter:
    if cfg.encoder == "random-projection":
        return RandomProjectionAdapter(dim=cfg.encoder_dim, image_size=cfg.encoder_image_size, seed=cfg.data_seed)
    enc = EncoderConfig(weights_file=cfg.encoder_weights_file, weights_sha256=cfg.encoder_weights_sha256, image_size=cfg.encoder_image_size)
    return build_encoder("dinov2-b14", enc)


def make_adapter_from_dict(d: Dict[str, Any]) -> EncoderAdapter:
    """Importable factory for the extraction workers (an encoder is built inside each process, never pickled)."""
    return make_adapter(DataConfig.from_dict(d))


def resolve_device(cfg: DataConfig) -> str:
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _items_for(ctx: StageContext, cfg: DataConfig) -> Tuple[List[ImageItem], Path, List[str], Dict[str, Any]]:
    """-> (items, image root, class names, info).  Generates a tiny PNG tree when kind=png and no data_root is given."""
    info: Dict[str, Any] = {"dataset_id": "synthetic"}
    if cfg.kind == "png":
        if cfg.data_root:
            ad = ClassTreeAdapter(cfg.data_root)
            items = ad.items(cfg.max_sequences_per_category)
            info["dataset_id"] = "user-png-tree"
            return items, Path(cfg.data_root), ad.class_names(), info
        root = ctx.dir / "_work" / "png"
        items = write_png_dataset(root, n_classes=cfg.n_classes, seqs=cfg.seqs_per_class, frames=cfg.frames,
                                  size=cfg.encoder_image_size, seed=cfg.data_seed)
        return items, root, [f"class_{c}" for c in range(cfg.n_classes)], info
    if cfg.kind == "co3d":
        if not cfg.data_root:
            raise DataAuditError("kind=co3d needs data_root (a CO3D v2 directory you downloaded yourself; this code never downloads datasets)")
        rep = audit_co3d(cfg.data_root, cfg.categories or None, max_sequences=cfg.max_sequences_per_category or None)
        info.update({"dataset_id": "co3d", "co3d_audit": {"ok": rep.ok, "issues": rep.issues[:20], "warnings": rep.warnings[:20],
                                                         "n_categories": rep.n_categories, "n_sequences": rep.n_sequences,
                                                         "n_frames": rep.n_frames, "per_category": rep.per_category}})
        rep.raise_if_bad()
        ad = CO3DAdapter(cfg.data_root, cfg.categories or None)
        missing = sorted(set(cfg.ood_categories) - set(ad.categories))
        if missing:
            raise DataAuditError(f"ood_categories {missing} are not under data_root (found: {sorted(ad.categories)[:60]})")
        cats = sorted(c for c in ad.categories if c not in set(cfg.ood_categories))
        info["ood_categories_held_out"] = sorted(cfg.ood_categories)
        index = {c: i for i, c in enumerate(cats)}
        items: List[ImageItem] = []
        for c in cats:
            fr = ad.frames(c)
            if cfg.max_sequences_per_category:
                keep = sorted({f.sequence for f in fr})[:cfg.max_sequences_per_category]
                fr = [f for f in fr if f.sequence in set(keep)]
            items += ad.image_items(ad.subsample(fr, cfg.per_sequence), index)
        return items, Path(cfg.data_root), cats, info
    raise ConfigError(f"no image route for kind={cfg.kind}")


def _store_name(cfg: DataConfig) -> str:
    """A degraded dataset never shares a feature store with the clean one (the identity is part of the name and of the store's preprocess id)."""
    d = cfg.degradation().identity()
    return cfg.store_name + ("_" + d if d else "")


def _ood_items(cfg: DataConfig) -> Tuple[List[ImageItem], List[str]]:
    ad = CO3DAdapter(cfg.data_root, list(cfg.ood_categories))
    cats = sorted(cfg.ood_categories)
    index = {c: i for i, c in enumerate(cats)}
    items: List[ImageItem] = []
    for c in cats:
        fr = ad.frames(c)
        if cfg.max_sequences_per_category:
            keep = set(sorted({f.sequence for f in fr})[:cfg.max_sequences_per_category])
            fr = [f for f in fr if f.sequence in keep]
        items += ad.image_items(ad.subsample(fr, cfg.per_sequence), index)
    return items, cats


def _prefixed(v: ViewData, tag: str) -> ViewData:
    """Rename classes, sequences and images of a generated held-out set so they can never collide with the in-distribution ids."""
    from ..core.types import ClassSpace
    return ViewData(ClassSpace(tuple(f"{tag}_{n}" for n in v.classes.names)), v.cls, v.pmean, v.patches, v.side, v.labels, [f"{tag}-{x}" for x in v.seq_ids],
                    v.frame_ids, list(v.cameras), [f"{tag}-{x}" for x in v.image_ids], v.mask, v.visibility, v.quality, v.source, v.encoder_id)


def _drop_viewdata_by_image(vd: ViewData, drop: set) -> ViewData:
    """Return a copy of ``vd`` with rows whose image_id is in ``drop`` removed (arrays kept aligned)."""
    keep = [i for i, h in enumerate(vd.image_ids) if h not in drop]
    if len(keep) == len(vd.image_ids):
        return vd
    return ViewData(vd.classes,
                    vd.cls[keep],
                    vd.pmean[keep],
                    None if vd.patches is None else vd.patches[keep],
                    vd.side,
                    vd.labels[keep],
                    [vd.seq_ids[i] for i in keep],
                    vd.frame_ids[keep],
                    [vd.cameras[i] for i in keep],
                    [vd.image_ids[i] for i in keep],
                    None if vd.mask is None else vd.mask[keep],
                    None if vd.visibility is None else vd.visibility[keep],
                    None if vd.quality is None else vd.quality[keep],
                    vd.source, vd.encoder_id)


def _extract_ood(ctx: StageContext, cfg: DataConfig) -> Tuple[Optional[ViewData], Dict[str, Any], bool]:
    """Held-out categories: extracted with the SAME encoder into their own store; they never enter the class space or any split."""
    items, cats = _ood_items(cfg)
    name = _store_name(cfg) + "_ood"
    store_root = ctx.dir / "_work" / "store"
    root = Path(cfg.data_root)
    nprocs = resolve_procs(cfg.num_gpus) if cfg.num_gpus >= 2 else 1
    if nprocs >= 2:
        res = extract_features_parallel(items, root, f"{__name__}:make_adapter_from_dict", cfg.to_dict(), store_root, nprocs=nprocs, name=name,
                                        batch_size=cfg.extract_batch, shard_rows=cfg.shard_rows, grid=cfg.grid, session=ctx.session, logger=ctx.logger,
                               degrade=cfg.degradation())
    else:
        res = extract_features(items, root, make_adapter(cfg), store_root, name=name, device=resolve_device(cfg), batch_size=cfg.extract_batch,
                               shard_rows=cfg.shard_rows, grid=cfg.grid, session=ctx.session, logger=ctx.logger, degrade=cfg.degradation())
    if res["paused"]:
        return None, {"extraction": {"remaining": res["remaining"]}}, True
    if res["failed_images"]:
        raise DataAuditError(f"{res['failed_images']} held-out images could not be decoded")
    rd = FeatureStoreReader(store_root, name, verify=True)
    return ViewData.from_store(rd, cats, None), {"categories": cats}, False


def _extract_route(ctx: StageContext, cfg: DataConfig) -> Tuple[Optional[ViewData], Dict[str, Any], bool]:
    items, root, class_names, info = _items_for(ctx, cfg)
    store_root = ctx.dir / "_work" / "store"
    nprocs = resolve_procs(cfg.num_gpus) if cfg.num_gpus >= 2 else 1
    if nprocs >= 2:
        res = extract_features_parallel(items, root, f"{__name__}:make_adapter_from_dict", cfg.to_dict(), store_root, nprocs=nprocs, name=_store_name(cfg),
                                        batch_size=cfg.extract_batch, shard_rows=cfg.shard_rows, grid=cfg.grid, session=ctx.session, logger=ctx.logger,
                               degrade=cfg.degradation())
        info["encoder_id"] = res["encoder_id"]
    else:
        adapter = make_adapter(cfg)
        res = extract_features(items, root, adapter, store_root, name=_store_name(cfg), device=resolve_device(cfg), batch_size=cfg.extract_batch,
                               shard_rows=cfg.shard_rows, grid=cfg.grid, session=ctx.session, logger=ctx.logger, degrade=cfg.degradation())
        info["encoder_id"] = adapter.encoder_id
    info["extraction"] = {k: res[k] for k in ("shards_total", "shards_written", "failed_images", "paused", "remaining")}
    info["extraction"]["procs"] = nprocs                    # how the shards were produced (not part of any identity: shards do not depend on it)
    if res["paused"]:
        return None, info, True
    if res["failed_images"]:
        raise DataAuditError(f"{res['failed_images']} images could not be decoded; fix the data (undecodable files are never silently dropped)")
    rd = FeatureStoreReader(store_root, _store_name(cfg), verify=True)
    info["store_merkle"] = merkle_root(sorted(h for s in rd.shards for h in s["files"].values()))
    info["provenance_gaps"] = provenance_gaps(rd)
    masks = None
    if cfg.kind == "co3d":
        by_path = {it.path: it for it in items}
        metas = rd.all_metas()
        out = ctx.dir / "_work" / "mask_grids.npz"
        n = write_mask_grids([by_path[m["path"]] for m in metas], root, [m["image_sha256"] for m in metas], cfg.grid, out)
        info["mask_supervision_rows"] = n
        info["mask_coverage"] = (n / len(metas)) if metas else 0.0
        masks = load_mask_grids(out) if n > 0 else None
    vd = ViewData.from_store(rd, class_names, masks)
    return vd, info, False


def _feature_store_route(cfg: DataConfig) -> Tuple[ViewData, Dict[str, Any]]:
    if not cfg.cache_root:
        raise DataAuditError("kind=feature_store needs cache_root (the directory that contains <store_name>/STORE.json)")
    rd = FeatureStoreReader(cfg.cache_root, cfg.store_name, verify=True)
    info = {"dataset_id": "feature-store", "encoder_id": rd.encoder_id, "preprocess_id": rd.preprocess_id,
            "store_merkle": merkle_root(sorted(h for s in rd.shards for h in s["files"].values())), "provenance_gaps": provenance_gaps(rd)}
    return ViewData.from_store(rd, list(cfg.class_names)), info


def provenance_gaps(rd: FeatureStoreReader) -> int:
    """Rows of a feature store that cannot be traced back to an image, a sequence, an encoder and a preprocessing: 0 = complete provenance."""
    if not rd.encoder_id or not rd.preprocess_id:
        return len(rd)
    need = ("image_sha256", "path", "sequence_id", "feature_sha256")
    return sum(1 for m in rd.all_metas() if any(not m.get(k) for k in need))


# ------------------------------------------------------------------------------------------------------------------ audit
def audit_viewdata(vd: ViewData, parts: Dict[SplitRole, List[str]], cfg: DataConfig, info: Dict[str, Any]) -> Dict[str, Any]:
    issues: List[str] = []
    warns: List[str] = []
    C = vd.classes.n
    seq_cls = vd.sequence_classes()
    # structure
    if not (np.isfinite(vd.cls).all() and np.isfinite(vd.pmean).all() and (vd.patches is None or np.isfinite(vd.patches).all())):
        issues.append("non-finite feature values")
    if vd.labels.min() < 0 or vd.labels.max() >= C:
        issues.append("labels outside the class space")
    for s, idx in vd.seq_index.items():
        if len(set(vd.labels[idx].tolist())) != 1:
            issues.append(f"sequence {s} has more than one label")
        if len(idx) < 2:
            issues.append(f"sequence {s} has a single view (multi-view data needs >= 2)")
        elif len(idx) < 4:
            warns.append(f"sequence {s} has only {len(idx)} views")
    # splits
    try:
        check_disjoint(parts)
        disjoint = True
    except Exception as e:  # noqa: BLE001
        disjoint = False
        issues.append(f"splits not sequence-disjoint: {e}")
    all_parts = [s for v in parts.values() for s in v]
    if set(all_parts) != set(seq_cls) or len(all_parts) != len(set(all_parts)):
        issues.append("the partition does not cover every sequence exactly once")
    class_cov: Dict[str, Dict[str, int]] = {}
    for r in ROLE_ORDER:
        cnt = np.zeros(C, int)
        for s in parts[r]:
            cnt[vd.classes.index(seq_cls[s])] += 1
        class_cov[r.value] = {vd.classes.names[c]: int(cnt[c]) for c in range(C)}
        if not parts[r]:
            issues.append(f"split {r.value} is empty")
        elif r == SplitRole.TRAIN and (cnt == 0).any():
            issues.append("some class has no TRAIN sequence")
        elif (cnt == 0).any():
            warns.append(f"split {r.value} lacks sequences of {int((cnt == 0).sum())} class(es)")
    # leakage by image identity
    role_of = {s: r for r, v in parts.items() for s in v}
    seen: Dict[str, SplitRole] = {}
    dup_cross = 0
    for i, img in enumerate(vd.image_ids):
        r = role_of[vd.seq_ids[i]]
        if img in seen and seen[img] != r:
            dup_cross += 1
        seen.setdefault(img, r)
    if dup_cross:
        issues.append(f"{dup_cross} images (by content hash) appear in more than one split")
    # provenance / cameras / masks
    n_cam = sum(c is not None for c in vd.cameras)
    if n_cam < len(vd):
        warns.append(f"{len(vd) - n_cam} of {len(vd)} views have no camera (pose-conditioned stages degrade to appearance-only)")
    if cfg.kind != "synthetic" and not vd.encoder_id:
        issues.append("encoder id is not recorded")
    rights_id = info.get("dataset_id", "synthetic")
    pol = UploadPolicy.default()
    rights = pol.rights.get(rights_id)
    try:
        pol.check("raw_images", [rights_id])
        raw_ok = False
    except UploadRefused:
        raw_ok = True
    rights_reviewed = None if (rights is None or rights.allow_derived_upload is None) else bool(rights.allow_derived_upload)
    audit = {
        "passed": not issues, "issues": issues, "warnings": warns,
        "stats": {"n_rows": len(vd), "n_sequences": len(seq_cls), "n_classes": C, "dim": vd.dim, "side": vd.side,
                  "has_patches": vd.patches is not None, "has_supervision_masks": vd.mask is not None, "camera_fraction": n_cam / len(vd),
                  "sequences_per_split": {r.value: len(parts[r]) for r in ROLE_ORDER},
                  "rows_per_split": {r.value: int(sum(len(vd.seq_index[s]) for s in parts[r])) for r in ROLE_ORDER}},
        "class_coverage": class_cov,
        "invariants": {"audit_passed": not issues, "splits_sequence_disjoint": disjoint, "partition_hash_recorded": True,
                       "raw_images_never_uploaded": raw_ok},
        "rights": {"dataset_id": rights_id, "licence": None if rights is None else rights.licence, "derived_upload_reviewed": rights_reviewed,
                   "note": "derived_upload_rights_reviewed is only asserted when a review exists; unreviewed rights leave the invariant unevaluated"},
        "source": info,
    }
    if rights_reviewed is not None:
        audit["invariants"]["derived_upload_rights_reviewed"] = rights_reviewed
    return audit


# ------------------------------------------------------------------------------------------------------------------ the stage
def run_s0(ctx: StageContext) -> StageOutcome:
    cfg: DataConfig = ctx.cfg                         # type: ignore[assignment]
    notes: List[str] = []
    info: Dict[str, Any] = {"dataset_id": "synthetic"}
    if cfg.kind == "synthetic":
        vd = ViewData.from_synthetic(make_multiview_dataset(n_classes=cfg.n_classes, seqs_per_class=cfg.seqs_per_class, frames=cfg.frames,
                                                            dim=cfg.dim, side=cfg.side, seed=cfg.data_seed, class_sep=cfg.synthetic_class_sep,
                                                            noise_sigma=cfg.synthetic_noise))
        notes.append("synthetic fixture: exercises code paths and invariants only; its numbers say nothing about real images")
    elif cfg.kind == "feature_store":
        vd, info = _feature_store_route(cfg)
    else:
        vd0, info, paused = _extract_route(ctx, cfg)
        if paused:
            return StageOutcome(StageStatus.PAUSED, notes=["extraction paused at a shard boundary; run `resume` to continue"],
                                metrics={"extraction": info.get("extraction")})
        vd = vd0                                      # type: ignore[assignment]
        if cfg.encoder == "random-projection":
            notes.append("features come from the CPU stand-in encoder (random projection), NOT DINOv2: plumbing only")
    vd_ood: Optional[ViewData] = None
    if cfg.kind == "co3d" and cfg.ood_categories:
        vd_ood, ood_info, paused = _extract_ood(ctx, cfg)
        if paused:
            return StageOutcome(StageStatus.PAUSED, notes=["held-out-category extraction paused at a shard boundary; run `resume` to continue"], metrics=ood_info)
    elif cfg.kind == "synthetic" and cfg.ood_synthetic_classes > 0:
        vd_ood = ViewData.from_synthetic(make_multiview_dataset(n_classes=cfg.ood_synthetic_classes, seqs_per_class=cfg.seqs_per_class, frames=cfg.frames,
                                                                dim=cfg.dim, side=cfg.side, seed=cfg.data_seed + 7919, class_sep=cfg.synthetic_class_sep,
                                                                noise_sigma=cfg.synthetic_noise))
        vd_ood = _prefixed(vd_ood, "ood")
        notes.append("synthetic held-out classes: plumbing only")
    seq_cls = vd.sequence_classes()
    parts = stratified_partition(seq_cls, cfg.split_salt, fractions_of(cfg))
    audit = audit_viewdata(vd, parts, cfg, info)
    if vd_ood is not None:
        overlap = len(set(vd.image_ids) & set(vd_ood.image_ids))
        seq_overlap = len(set(vd.seq_ids) & set(vd_ood.seq_ids))
        deduped = 0
        if seq_overlap:
            pass  # handled below as a hard block
        elif overlap:
            # A handful of image files can be byte-identical across categories in CO3D even though their
            # sequences are disjoint.  That is a real (if tiny) leakage, so drop those frames from the
            # held-out set rather than silently keeping them (or weakening the audit).
            drop = set(vd.image_ids) & set(vd_ood.image_ids)
            before = len(vd_ood)
            vd_ood = _drop_viewdata_by_image(vd_ood, drop)
            deduped = before - len(vd_ood)
            notes.append(f"deduplicated {deduped} held-out frame(s) whose image bytes also appear in the in-distribution set")
            overlap = len(set(vd.image_ids) & set(vd_ood.image_ids))
            seq_overlap = len(set(vd.seq_ids) & set(vd_ood.seq_ids))
        audit["ood"] = {"n_rows": len(vd_ood), "n_sequences": len(vd_ood.sequence_classes()), "categories": list(vd_ood.classes.names),
                        "image_overlap_with_in_distribution": overlap, "sequence_overlap_with_in_distribution": seq_overlap,
                        "deduplicated_images": deduped,
                        "role": "held-out novel categories: not in the class space, not in any split; used only to evaluate shift detection and abstention"}
        if overlap or seq_overlap:
            audit["issues"].append(f"held-out set shares {overlap} images / {seq_overlap} sequences with the in-distribution data")
            audit["passed"] = False
            audit["invariants"]["audit_passed"] = False
        if set(vd_ood.classes.names) & set(vd.classes.names):
            audit["issues"].append("held-out categories overlap the in-distribution class space")
            audit["passed"] = False
            audit["invariants"]["audit_passed"] = False
        vd_ood.save(ctx.dir / "ood_viewdata", compact=cfg.kind != "synthetic")
    ph = partition_hash(parts)
    vd.save(ctx.dir / "viewdata", compact=cfg.kind != "synthetic")
    atomic_write_text(ctx.dir / "splits.json", json.dumps({
        "salt": cfg.split_salt, "fractions": {r.value: f for r, f in fractions_of(cfg).items()}, "unit": "sequence",
        "partition_hash": ph, "roles": {r.value: sorted(v) for r, v in parts.items()}}, indent=2, sort_keys=True))
    ctx.write_json("audit.json", audit)
    data_hash = sha256_obj({"data": vd.content_hash(), "partition": ph})[:20]
    metrics = {"n_rows": len(vd), "n_sequences": len(seq_cls), "n_classes": vd.classes.n, "dim": vd.dim, "side": vd.side,
               "data_hash": data_hash, "partition_hash": ph, "source": vd.source, "encoder_id": vd.encoder_id}
    claims = [f"scope={cfg.scope}: data audit {'passed' if audit['passed'] else 'FAILED'} for kind={cfg.kind}; no research claim"]
    if not audit["passed"]:
        return StageOutcome(StageStatus.BLOCKED, metrics, notes, claims, audit["invariants"],
                            blocked_reason="data audit failed: " + "; ".join(audit["issues"][:5]), data_hash=data_hash)
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, audit["invariants"], data_hash=data_hash)
