"""S13 extension stage: report-only encoder bench (not in run_all; default encoder never changes).

Builds each configured encoder kind (licence-gated), extracts features on a seeded subsample of image items
into per-encoder separate store roots, and calls the library ``benchmark_encoders``.  Blocked encoders are
recorded, not crashed; the stage is BLOCKED only when no encoder can run.  No real weights are exercised in CI.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np

from ..core.errors import ConfigError, DependencyUnavailable, IntegrityError, StageBlocked
from ..core.hashing import sha256_obj
from ..core.seed import derive_seed
from ..datasets import ViewData
from ..encoders import (EncoderConfig, FeatureStoreReader, LicenseReviewRequired, benchmark_encoders, build_encoder, extract_features)
from .cfg_encoder_bench import EncoderBenchConfig
from .context import StageContext, StageOutcome, StageStatus
from .stage_data import _items_for


def _subsample_items(items: Sequence[Any], classes: Sequence[str], max_rows: int, seed: int):
    """Seeded, class-stratified subsample of items; returns (items, {class_name: chosen_rows})."""
    items = list(items)
    total = len(items)
    groups: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        label = getattr(it, "label", None)
        if label is not None and 0 <= int(label) < len(classes):
            key = str(classes[int(label)])
        else:
            key = "unlabelled"
        groups.setdefault(key, []).append(i)
    names = sorted(groups)
    if total <= int(max_rows):
        counts = {k: len(groups[k]) for k in names}
        return items, counts
    rng = np.random.default_rng(derive_seed("w8-s13-subsample", int(seed)))
    raw = {k: float(max_rows) * len(groups[k]) / float(total) for k in names}
    quota = {k: min(len(groups[k]), int(np.floor(raw[k]))) for k in names}
    remaining = int(max_rows) - sum(quota.values())
    for k in sorted(names, key=lambda n: (-(raw[n] - quota[n]), n)):
        if remaining <= 0:
            break
        if quota[k] < len(groups[k]):
            quota[k] += 1
            remaining -= 1
    if remaining > 0:                                      # fill any capacity left after caps
        for k in names:
            if remaining <= 0:
                break
            add = min(remaining, len(groups[k]) - quota[k])
            quota[k] += add
            remaining -= add
    chosen: List[int] = []
    counts: Dict[str, int] = {}
    for k in names:
        idx = np.array(groups[k], dtype=np.int64)
        rng.shuffle(idx)
        take = idx[:quota[k]].tolist()
        chosen.extend(take)
        counts[k] = len(take)
    return [items[i] for i in sorted(chosen)], counts


def run_s13(ctx: StageContext) -> StageOutcome:
    cfg: EncoderBenchConfig = ctx.cfg                                    # type: ignore[assignment]
    ctx.upstream_dir("S0")                                               # S13 depends on S0
    try:
        items, root, classes, info = _items_for(ctx, ctx.data_cfg)       # type: ignore[arg-type]
    except ConfigError as e:
        raise StageBlocked(f"S13 needs image items / S0 data: {e}") from e
    items, per_class_counts = _subsample_items(items, classes, int(cfg.max_rows), int(ctx.seed))
    if not items:
        raise StageBlocked("S13 has no image items to benchmark")
    adapters, datasets, timings, blocked = [], {}, {}, {}
    for kind in cfg.encoders:
        ecfg = EncoderConfig(image_size=int(cfg.image_size), license_acknowledged=bool(cfg.license_acknowledged))
        if cfg.patch_size_override:
            ecfg = ecfg.with_overrides(patch_size=int(cfg.patch_size_override))
        try:
            adapter = build_encoder(kind, ecfg)
        except (LicenseReviewRequired, NotImplementedError, DependencyUnavailable, IntegrityError, ConfigError) as e:
            blocked[kind] = f"{type(e).__name__}: {e}"
            continue
        shard_rows = max(1, len(items))
        t0 = time.time()
        try:
            res = extract_features(items, root, adapter, ctx.dir / "stores" / kind, name="features", device=str(cfg.device),
                                   batch_size=int(cfg.batch_size), shard_rows=shard_rows, grid=2, mode="resize_squash",
                                   session=ctx.session, logger=None)
        except Exception as e:  # noqa: BLE001  (an encoder that cannot load/extract is recorded as blocked)
            blocked[kind] = f"{type(e).__name__}: {e}"
            continue
        dt = time.time() - t0
        if res.get("paused"):
            return StageOutcome(StageStatus.PAUSED, {"encoder": kind, "remaining": res.get("remaining")},
                                [f"paused during extraction for {kind}"])
        if res.get("failed_images"):
            blocked[kind] = f"DataAuditError: {res['failed_images']} images could not be decoded"
            continue
        rd = FeatureStoreReader(ctx.dir / "stores" / kind, "features", verify=True)
        vd = ViewData.from_store(rd, classes, None)
        adapters.append((kind, adapter))
        datasets[kind] = (vd, None)
        timings[kind] = (1000.0 * dt / max(len(items), 1)) if cfg.measure_speed else float("nan")
    if not adapters:
        return StageOutcome(StageStatus.BLOCKED, {"blocked": blocked}, [f"no encoder could run: {sorted(blocked)}"],
                            [], {"licence_gated": True}, blocked_reason="no configured encoder could run")
    bench = benchmark_encoders(adapters, datasets, seed=ctx.seed, n_boot=cfg.n_boot, timings=timings,
                               run_openset=cfg.run_openset)
    invariants = {
        "default_encoder_unchanged": True,                              # stage never writes DataConfig/run config
        "no_cache_overwrite": True,                                     # separate store root per encoder kind
        "licence_gated": True,                                          # review-required kinds without ack are blocked above
    }
    notes = ["REPORT-ONLY; nothing here changes the default encoder",
             "AnyUp weights licence is unresolved; DINOv3 is licence-gated (B-007)",
             "open-set AUROC is absent in S13: no OOD source is wired (ood_viewdata=None)"]
    report = {"bench": bench, "blocked": blocked, "dataset_info": info, "subsample_rows": len(items),
              "subsample_rows_per_class": per_class_counts,
              "identity_digest": sha256_obj({"rows": len(items), "per_class": per_class_counts,
                                             "encoders": [n for n, _ in adapters]})[:16],
              "notes": notes}
    ctx.write_json("encoder_bench.json", report)
    claims = [f"scope={ctx.scope}: report-only encoder comparison on {len(items)} subsampled items; "
              f"encoders run: {[n for n, _ in adapters]}; blocked: {sorted(blocked)}; no default changes"]
    return StageOutcome(StageStatus.DONE, {"encoders": bench["encoders"], "comparison": bench["comparison"],
                                           "blocked": blocked, "subsample_rows_per_class": per_class_counts,
                                           "notes": bench["notes"]},
                        report["notes"], claims, invariants)
