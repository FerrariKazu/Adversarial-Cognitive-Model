"""Sharded, resumable feature cache with per-row provenance.

Per row we store (float16):  cls[D], patch_mean[D], grid[g*g, D], optional inter[L, D].
A shard is a directory written under a temporary name, then renamed; its ``receipt.json`` is written
LAST and is the commit point (a shard without a receipt does not exist).  Receipts carry the SHA-256
of every array file, the encoder id, preprocess id and per-row hashes, so every cached feature can be
traced to the image bytes and the exact encoder revision that produced it.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import IntegrityError
from ..core.hashing import atomic_write_text, sha256_array, sha256_file, sha256_obj
from ..core.types import FeatureRef

LAYOUT = "cls+patchmean+grid{g}"
ARRAYS = ("cls", "pmean", "grid", "inter")


@dataclass(frozen=True)
class StoreSpec:
    dim: int
    grid: int = 4                 # tokens per side stored per image (0 = none)
    n_inter: int = 0              # number of intermediate CLS vectors
    dtype: str = "float16"

    @property
    def layout(self) -> str:
        return LAYOUT.format(g=self.grid) + (f"+inter{self.n_inter}" if self.n_inter else "")


def row_hash(cls, pmean, grid, inter) -> str:
    parts = [sha256_array(a) for a in (cls, pmean) if a is not None]
    if grid is not None:
        parts.append(sha256_array(grid))
    if inter is not None:
        parts.append(sha256_array(inter))
    return sha256_obj(parts)


class FeatureStoreWriter:
    def __init__(self, root: str | Path, spec: StoreSpec, encoder_id: str, preprocess_id: str, name: str = "features"):
        self.root = Path(root) / name
        self.spec, self.encoder_id, self.preprocess_id, self.name = spec, encoder_id, preprocess_id, name
        self.root.mkdir(parents=True, exist_ok=True)
        meta = {"spec": spec.__dict__, "encoder_id": encoder_id, "preprocess_id": preprocess_id, "layout": spec.layout}
        p = self.root / "STORE.json"
        if p.exists():
            old = json.loads(p.read_text(encoding="utf-8"))
            if old != meta:
                raise IntegrityError(f"feature store {self.root} already exists with different spec/encoder: {old} vs {meta}")
        else:
            atomic_write_text(p, json.dumps(meta, sort_keys=True))

    def shard_dir(self, shard_id: int) -> Path:
        return self.root / f"shard_{shard_id:06d}"

    def is_complete(self, shard_id: int) -> bool:
        return (self.shard_dir(shard_id) / "receipt.json").exists()

    def completed(self) -> List[int]:
        return sorted(int(p.parent.name.split("_")[1]) for p in self.root.glob("shard_*/receipt.json"))

    def write_shard(self, shard_id: int, cls: np.ndarray, pmean: np.ndarray, grid: Optional[np.ndarray],
                    inter: Optional[np.ndarray], metas: Sequence[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
        n = len(metas)
        assert cls.shape == (n, self.spec.dim) and pmean.shape == (n, self.spec.dim)
        dt = np.dtype(self.spec.dtype)
        cls, pmean = cls.astype(dt), pmean.astype(dt)
        grid = grid.astype(dt) if grid is not None else None
        inter = inter.astype(dt) if inter is not None else None
        final = self.shard_dir(shard_id)
        tmp = final.with_name(f".{final.name}.tmp{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        files = {}
        for nm, arr in (("cls", cls), ("pmean", pmean), ("grid", grid), ("inter", inter)):
            if arr is not None:
                np.save(tmp / f"{nm}.npy", arr)
                files[nm] = sha256_file(tmp / f"{nm}.npy")
        rows = []
        for i, m in enumerate(metas):
            m = dict(m)
            m["feature_sha256"] = row_hash(cls[i], pmean[i], None if grid is None else grid[i], None if inter is None else inter[i])
            rows.append(m)
        with open(tmp / "meta.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        files["meta"] = sha256_file(tmp / "meta.jsonl")
        receipt = {"shard_id": shard_id, "n": n, "files": files, "encoder_id": self.encoder_id,
                   "preprocess_id": self.preprocess_id, "layout": self.spec.layout, "extra": extra or {}}
        if final.exists():                      # an incomplete older attempt without receipt
            shutil.rmtree(final)
        os.replace(tmp, final)
        atomic_write_text(final / "receipt.json", json.dumps(receipt, sort_keys=True))   # commit point
        return receipt


class FeatureStoreReader:
    def __init__(self, root: str | Path, name: str = "features", verify: bool = False):
        self.root = Path(root) / name
        meta = json.loads((self.root / "STORE.json").read_text(encoding="utf-8"))
        self.spec = StoreSpec(**meta["spec"])
        self.encoder_id, self.preprocess_id = meta["encoder_id"], meta["preprocess_id"]
        self.shards: List[Dict[str, Any]] = []
        self._mm: Dict[Tuple[int, str], np.ndarray] = {}
        self._meta: Dict[int, List[Dict[str, Any]]] = {}
        for rp in sorted(self.root.glob("shard_*/receipt.json")):
            r = json.loads(rp.read_text(encoding="utf-8"))
            self.shards.append(r)
        self.offsets = np.cumsum([0] + [s["n"] for s in self.shards])
        if verify:
            for s in self.shards:
                self.verify_shard(s["shard_id"])
        self._key: Optional[Dict[str, int]] = None

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def verify_shard(self, shard_id: int) -> None:
        d = self.root / f"shard_{shard_id:06d}"
        r = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
        for nm, h in r["files"].items():
            fn = d / ("meta.jsonl" if nm == "meta" else f"{nm}.npy")
            if sha256_file(fn) != h:
                raise IntegrityError(f"{fn} sha256 mismatch")

    def _locate(self, i: int) -> Tuple[int, int]:
        if not 0 <= i < len(self):
            raise IndexError(i)
        s = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return s, i - int(self.offsets[s])

    def _arr(self, s: int, nm: str) -> Optional[np.ndarray]:
        k = (s, nm)
        if k not in self._mm:
            p = self.root / f"shard_{self.shards[s]['shard_id']:06d}" / f"{nm}.npy"
            self._mm[k] = np.load(p, mmap_mode="r") if p.exists() else None
        return self._mm[k]

    def metas(self, s: int) -> List[Dict[str, Any]]:
        if s not in self._meta:
            p = self.root / f"shard_{self.shards[s]['shard_id']:06d}" / "meta.jsonl"
            self._meta[s] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        return self._meta[s]

    def meta(self, i: int) -> Dict[str, Any]:
        s, r = self._locate(i)
        return self.metas(s)[r]

    def get(self, i: int, what: str = "cls") -> Optional[np.ndarray]:
        s, r = self._locate(i)
        a = self._arr(s, what)
        return None if a is None else np.asarray(a[r], dtype=np.float32)

    def get_many(self, idx: Sequence[int], what: str = "cls") -> np.ndarray:
        return np.stack([self.get(int(i), what) for i in idx])

    def all(self, what: str = "cls") -> np.ndarray:
        parts = []
        for s in range(len(self.shards)):
            a = self._arr(s, what)
            if a is None:
                raise KeyError(what)
            parts.append(np.asarray(a, dtype=np.float32))
        return np.concatenate(parts) if parts else np.zeros((0, self.spec.dim), np.float32)

    def all_metas(self) -> List[Dict[str, Any]]:
        return [m for s in range(len(self.shards)) for m in self.metas(s)]

    def index_by_key(self, key: str = "image_sha256") -> Dict[str, int]:
        if self._key is None:
            self._key = {}
            for i, m in enumerate(self.all_metas()):
                self._key.setdefault(m[key], i)
        return self._key

    def feature_ref(self, i: int, shard_rel: str = "") -> FeatureRef:
        s, r = self._locate(i)
        m = self.metas(s)[r]
        return FeatureRef(f"{shard_rel or self.root.name}/shard_{self.shards[s]['shard_id']:06d}", r, self.encoder_id,
                          m["feature_sha256"], self.spec.layout)

    def verify_row(self, i: int) -> bool:
        s, r = self._locate(i)
        m = self.metas(s)[r]
        grid, inter = self._arr(s, "grid"), self._arr(s, "inter")
        h = row_hash(np.asarray(self._arr(s, "cls")[r]), np.asarray(self._arr(s, "pmean")[r]),
                     None if grid is None else np.asarray(grid[r]), None if inter is None else np.asarray(inter[r]))
        return h == m["feature_sha256"]
