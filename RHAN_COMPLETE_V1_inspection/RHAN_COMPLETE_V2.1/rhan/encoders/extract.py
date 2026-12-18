"""Resumable (per-shard) feature extraction, optionally one independent process per GPU.

Shard k covers items [k*S, (k+1)*S) of the manifest order; process ``rank`` of ``world`` handles shards
with ``k % world == rank``.  Completed shards (receipt present) are skipped, so a killed session loses at
most one shard per process.  Each process owns exactly one device — there is no DataParallel and no
shared state between processes, which is both simpler and the recommended T4x2 pattern for
feature extraction (benchmark DDP before preferring anything else).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from ..core.log import JsonlLogger
from ..core.types import CameraView
from ..training.session import SessionManager
from ..training.spawn import SessionSpec, resolve_ref, run_spawned
from .adapters import EncoderAdapter
from .degrade import DegradationSpec, degrade_chw
from .feature_store import FeatureStoreWriter, StoreSpec
from .preprocess import load_and_hash, normalise, preprocess_id


@dataclass
class ImageItem:
    path: str                      # relative to ``root``
    sequence_id: str
    frame_id: int
    source_id: str = "dataset"
    camera: Optional[CameraView] = None
    label: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def pool_grid(patches: torch.Tensor, side: int, grid: int) -> torch.Tensor:
    B, N, D = patches.shape
    x = patches.transpose(1, 2).reshape(B, D, side, side)
    return torch.nn.functional.adaptive_avg_pool2d(x.float(), grid).flatten(2).transpose(1, 2)


def extract_features(items: Sequence[ImageItem], root: str | Path, adapter: EncoderAdapter, store_root: str | Path,
                     name: str = "features", device: str = "cpu", batch_size: int = 64, shard_rows: int = 1024,
                     grid: int = 4, mode: str = "resize_squash", rank: int = 0, world: int = 1,
                     session: Optional[SessionManager] = None, logger: Optional[JsonlLogger] = None,
                     n_inter: int = 0, io_threads: int = 4, max_shards: Optional[int] = None,
                     degrade: Optional[DegradationSpec] = None) -> Dict[str, Any]:
    root = Path(root)
    deg = degrade if (degrade is not None and degrade.active) else None
    adapter.to(device)
    spec = StoreSpec(adapter.dim, grid, n_inter)
    writer = FeatureStoreWriter(store_root, spec, adapter.encoder_id, preprocess_id(adapter.image_size, mode) + ("+" + deg.identity() if deg else ""), name)
    log = logger or JsonlLogger(None, echo=False)
    n_shards = -(-len(items) // shard_rows)
    todo = [k for k in range(n_shards) if k % world == rank and not writer.is_complete(k)]
    if max_shards is not None:
        todo = todo[:max_shards]
    done, failed_total, t0 = 0, 0, time.time()
    pool = ThreadPoolExecutor(io_threads)
    paused = False
    for k in todo:
        if session is not None and session.should_stop():
            paused = True
            break
        chunk = items[k * shard_rows:(k + 1) * shard_rows]
        cls_l, pm_l, grid_l, int_l, metas, failed = [], [], [], [], [], []
        for b0 in range(0, len(chunk), batch_size):
            sub = chunk[b0:b0 + batch_size]
            res = list(pool.map(lambda it: _safe_load(root / it.path, adapter.image_size, mode), sub))
            ok = [(it, r) for it, r in zip(sub, res) if r is not None]
            failed += [it.path for it, r in zip(sub, res) if r is None]
            if not ok:
                continue
            x = torch.from_numpy(np.stack([degrade_chw(r[0], r[1], deg) if deg else r[0] for _, r in ok]))
            x = normalise(x).to(device)
            with torch.no_grad(), torch.autocast(torch.device(device).type, dtype=torch.float16,
                                                 enabled=torch.device(device).type == "cuda"):
                cls, patches, inter = adapter.tokens(x)
            cls_l.append(cls.float().cpu().numpy())
            pm_l.append(patches.float().mean(1).cpu().numpy())
            if grid:
                grid_l.append(pool_grid(patches, adapter.grid_hw, grid).cpu().numpy())
            if n_inter and inter:
                int_l.append(torch.stack(inter, 1).float().cpu().numpy())
            for it, (_, sha, hw) in ok:
                metas.append({"image_sha256": sha, "hash_kind": "file_bytes", "path": it.path, "sequence_id": it.sequence_id,
                              "frame_id": it.frame_id, "source_id": it.source_id, "label": it.label,
                              "image_hw": list(hw), "camera": it.camera.to_dict() if it.camera else None,
                              "extra": it.extra})
        if metas:
            writer.write_shard(k, np.concatenate(cls_l), np.concatenate(pm_l), np.concatenate(grid_l) if grid_l else None,
                               np.concatenate(int_l) if int_l else None, metas, {"failed": failed})
        done += 1
        failed_total += len(failed)
        log.event("shard_done", shard=k, rows=len(metas), failed=len(failed))
    pool.shutdown()
    return {"shards_total": n_shards, "shards_written": done, "failed_images": failed_total, "paused": paused,
            "seconds": time.time() - t0, "encoder_id": adapter.encoder_id,
            "remaining": [k for k in range(n_shards) if not writer.is_complete(k)]}


def _safe_load(path: Path, size: int, mode: str):
    try:
        return load_and_hash(path, size, mode)
    except Exception:  # noqa: BLE001 — undecodable files are reported, never silently dropped
        return None


def extract_worker(items: Sequence[ImageItem], root: str, adapter_factory: str, factory_arg: Any, store_root: str, name: str, batch_size: int,
                   shard_rows: int, grid: int, mode: str, n_inter: int, io_threads: int, max_shards: Optional[int], session: Optional[SessionManager] = None,
                   degrade: Optional[DegradationSpec] = None) -> Dict[str, Any]:
    """One extraction process of a shard-parallel run: rank r owns ``cuda:r`` (or the CPU when CUDA is absent) and shards ``k % world == r``."""
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    adapter = resolve_ref(adapter_factory)(factory_arg)
    out = extract_features(items, root, adapter, store_root, name=name, device=device, batch_size=batch_size, shard_rows=shard_rows, grid=grid, mode=mode,
                           rank=rank, world=world, session=session, n_inter=n_inter, io_threads=io_threads, max_shards=max_shards, degrade=degrade)
    out["rank"] = rank
    return out


def extract_features_parallel(items: Sequence[ImageItem], root: str | Path, adapter_factory: str, factory_arg: Any, store_root: str | Path, *, nprocs: int,
                              name: str = "features", batch_size: int = 64, shard_rows: int = 1024, grid: int = 4, mode: str = "resize_squash",
                              session: Optional[SessionManager] = None, logger: Optional[JsonlLogger] = None, n_inter: int = 0, io_threads: int = 4,
                              max_shards: Optional[int] = None, degrade: Optional[DegradationSpec] = None) -> Dict[str, Any]:
    """``extract_features`` in ``nprocs`` processes (one per GPU).  The adapter is built INSIDE each process from ``adapter_factory`` (``"module:function"``)
    called with ``factory_arg`` - encoders hold device memory and are not sent between processes.  The result has the same keys as ``extract_features``;
    ``remaining`` is read back from the store, so it is right even if a worker stopped early.  Shards do not depend on which process wrote them."""
    log = logger or JsonlLogger(None, echo=False)
    t0 = time.time()
    per_rank = run_spawned(extract_worker, (list(items), str(root), adapter_factory, factory_arg, str(store_root), name, batch_size, shard_rows, grid, mode,
                                            n_inter, io_threads, max_shards, None if session is None else SessionSpec.of(session), degrade), {},
                           nprocs=nprocs, gather="all", stop_flag=None if session is None else session.should_stop)
    ids = {r["encoder_id"] for r in per_rank if r}
    if len(ids) != 1:
        raise RuntimeError(f"extraction workers disagree on the encoder identity: {sorted(ids)}")
    n_shards = per_rank[0]["shards_total"]
    base = Path(store_root) / name
    remaining = [k for k in range(n_shards) if not (base / f"shard_{k:06d}" / "receipt.json").exists()]
    out = {"shards_total": n_shards, "shards_written": sum(r["shards_written"] for r in per_rank), "failed_images": sum(r["failed_images"] for r in per_rank),
           "paused": any(r["paused"] for r in per_rank) or bool(remaining and max_shards is None), "seconds": time.time() - t0,
           "encoder_id": ids.pop(), "remaining": remaining, "procs": nprocs}
    log.event("extract_parallel_done", procs=nprocs, shards_written=out["shards_written"], remaining=len(remaining))
    return out
