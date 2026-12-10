"""``ViewData``: the single in-memory view of a multi-view dataset that every stage after feature extraction consumes.

Two sources, one shape:

* ``from_store``  - rows of a W0 feature store (CLS, patch-mean, pooled g x g grid tokens, camera, label, sequence) written by
  ``extract_features``.  This is the production route (real images -> frozen encoder -> cache).
* ``from_synthetic`` / ``save`` / ``load`` - the rich simulated fixture (full patch grid, ground-truth object masks) used for CPU smoke runs.

``mask`` holds SUPERVISION masks (TRAIN-time use only).  Whether a mask may be used at inference is decided by the mask provider
(``rhan.objects.masks``), never by the data object, and ground-truth masks never enter a production ledger (tested elsewhere).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.errors import ConfigError, DataAuditError
from ..core.hashing import atomic_write_text, sha256_bytes, sha256_obj
from ..core.types import CameraView, ClassSpace


@dataclass
class ViewData:
    classes: ClassSpace
    cls: np.ndarray                              # (N, D)
    pmean: np.ndarray                            # (N, D)
    patches: Optional[np.ndarray]                # (N, side*side, D) or None
    side: int
    labels: np.ndarray                           # (N,)
    seq_ids: List[str]
    frame_ids: np.ndarray                        # (N,)
    cameras: List[Optional[CameraView]]
    image_ids: List[str]
    mask: Optional[np.ndarray] = None            # (N, side, side) supervision masks
    visibility: Optional[np.ndarray] = None
    quality: Optional[np.ndarray] = None
    source: str = "unknown"
    encoder_id: str = ""
    seq_index: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.labels)
        for name in ("cls", "pmean"):
            if len(getattr(self, name)) != n:
                raise ConfigError(f"ViewData.{name} has {len(getattr(self, name))} rows, expected {n}")
        if len(self.seq_ids) != n or len(self.frame_ids) != n or len(self.cameras) != n or len(self.image_ids) != n:
            raise ConfigError("ViewData per-row fields must all have the same length")
        if self.patches is not None and self.patches.shape[:2] != (n, self.side * self.side):
            raise ConfigError(f"patches {self.patches.shape} inconsistent with side={self.side}")
        if self.mask is not None and self.mask.shape != (n, self.side, self.side):
            raise ConfigError(f"mask {self.mask.shape} inconsistent with side={self.side}")
        if not self.seq_index:
            idx: Dict[str, List[int]] = {}
            for i, s in enumerate(self.seq_ids):
                idx.setdefault(s, []).append(i)
            self.seq_index = {s: np.array(sorted(v, key=lambda i: int(self.frame_ids[i]))) for s, v in idx.items()}

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def dim(self) -> int:
        return int(self.cls.shape[1])

    def sequences(self) -> List[str]:
        return sorted(self.seq_index)

    def sequence_classes(self) -> Dict[str, str]:
        return {s: self.classes.names[int(self.labels[i[0]])] for s, i in self.seq_index.items()}

    def content_hash(self) -> str:
        """Identity of the data: ids, labels, sequences and a digest of the feature bytes (float16-rounded so it is stable)."""
        feat = sha256_bytes(np.ascontiguousarray(self.cls.astype(np.float16)).tobytes())
        return sha256_obj({"classes": list(self.classes.names), "labels": self.labels.tolist(), "seq": self.seq_ids,
                           "frames": self.frame_ids.tolist(), "images": self.image_ids, "feat": feat, "source": self.source})[:20]

    # ------------------------------------------------------------------ constructors
    @staticmethod
    def from_synthetic(d) -> "ViewData":
        return ViewData(d.classes, d.cls, d.pmean, d.patches, d.side, d.labels, list(d.seq_ids), d.frame_ids, list(d.cameras),
                        list(d.image_ids), d.mask, d.visibility, d.quality, "synthetic-patches", "synthetic")

    @staticmethod
    def from_store(reader, class_names: Sequence[str], mask_grids: Optional[Dict[str, np.ndarray]] = None) -> "ViewData":
        """Rows of a feature store.  ``mask_grids`` maps image_sha256 -> (g, g) occupancy (supervision only), e.g. from ``load_mask_grids``."""
        metas = reader.all_metas()
        if not metas:
            raise DataAuditError("the feature store is empty")
        labels = np.array([-1 if m.get("label") is None else int(m["label"]) for m in metas])
        if (labels < 0).any():
            raise DataAuditError("some stored rows have no label; supply labels at extraction time (ImageItem.label)")
        cls = reader.all("cls").astype(np.float32)
        pmean = reader.all("pmean").astype(np.float32)
        grid = reader.all("grid")
        side = 0
        patches = None
        if grid is not None:
            patches = grid.astype(np.float32)
            side = int(round(patches.shape[1] ** 0.5))
            if side * side != patches.shape[1]:
                raise DataAuditError("stored grid is not square")
        cams = [CameraView.from_dict(m["camera"]) if m.get("camera") else None for m in metas]
        mask = None
        if mask_grids is not None and patches is not None:
            miss = [m["image_sha256"] for m in metas if m["image_sha256"] not in mask_grids]
            if miss:
                # partial coverage: fill missing rows with zeros (degenerate target) instead of failing;
                # coverage is reported as mask_coverage in S0 info.
                g = next(iter(mask_grids.values())).shape[0] if mask_grids else 0
                zero = np.zeros((g, g), dtype=np.float32)
                mask = np.stack([mask_grids.get(m["image_sha256"], zero) for m in metas]).astype(np.float32)
            else:
                mask = np.stack([mask_grids[m["image_sha256"]] for m in metas]).astype(np.float32)
        return ViewData(ClassSpace(tuple(class_names)), cls, pmean, patches, side, labels, [m["sequence_id"] for m in metas],
                        np.array([int(m["frame_id"]) for m in metas]), cams, [m["image_sha256"] for m in metas], mask, None, None,
                        "feature-store", reader.encoder_id if hasattr(reader, "encoder_id") else "")

    # ------------------------------------------------------------------ persistence (npz + json) for the simulated route
    def save(self, directory: str | Path, compact: bool = False) -> Path:
        """``compact=True`` stores the feature arrays as float16 (what the feature store holds anyway); loading returns float32."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        dt = np.float16 if compact else np.float32
        arrays = {"cls": self.cls.astype(dt), "pmean": self.pmean.astype(dt), "labels": self.labels, "frame_ids": self.frame_ids}
        for name in ("patches", "mask", "visibility", "quality"):
            v = getattr(self, name)
            if v is not None:
                arrays[name] = v.astype(dt) if name == "patches" else v.astype(np.float32)
        tmp = d / "viewdata.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(d / "viewdata.npz")
        meta = {"classes": list(self.classes.names), "side": self.side, "seq_ids": self.seq_ids, "image_ids": self.image_ids,
                "cameras": [c.to_dict() if c is not None else None for c in self.cameras], "source": self.source, "encoder_id": self.encoder_id,
                "content_hash": self.content_hash()}
        atomic_write_text(d / "viewdata.json", json.dumps(meta, sort_keys=True))
        return d

    @staticmethod
    def load(directory: str | Path) -> "ViewData":
        d = Path(directory)
        meta = json.loads((d / "viewdata.json").read_text())
        z = np.load(d / "viewdata.npz")
        g = lambda k: z[k] if k in z.files else None  # noqa: E731
        f32 = lambda a: None if a is None else a.astype(np.float32)  # noqa: E731
        vd = ViewData(ClassSpace(tuple(meta["classes"])), f32(z["cls"]), f32(z["pmean"]), f32(g("patches")), int(meta["side"]), z["labels"],
                      meta["seq_ids"], z["frame_ids"], [CameraView.from_dict(c) if c else None for c in meta["cameras"]], meta["image_ids"],
                      g("mask"), g("visibility"), g("quality"), meta["source"], meta["encoder_id"])
        if vd.content_hash() != meta["content_hash"]:
            raise DataAuditError("viewdata content hash mismatch (corrupted or edited files)")
        return vd


# ------------------------------------------------------------------------------------------------------------------ mask supervision sidecar
def mask_grid_from_png(path: str | Path, grid: int) -> np.ndarray:
    """Area-averaged occupancy of a mask image at ``grid x grid`` (any non-zero mask pixel counts; first channel for RGB)."""
    from PIL import Image
    im = np.asarray(Image.open(path))
    if im.ndim == 3:
        im = im[..., 0]
    m = (im > 0).astype(np.float32)
    H, W = m.shape
    ys, xs = np.linspace(0, H, grid + 1).round().astype(int), np.linspace(0, W, grid + 1).round().astype(int)
    out = np.zeros((grid, grid), np.float32)
    for i in range(grid):
        for j in range(grid):
            cell = m[ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)]
            out[i, j] = float(cell.mean())
    return out


def write_mask_grids(items: Sequence[Any], root: str | Path, image_sha256: Sequence[str], grid: int, out_path: str | Path) -> int:
    """Compute supervision mask grids for items that carry ``extra['mask_path']`` and save them keyed by image hash.  Returns #written."""
    root = Path(root)
    arrs: Dict[str, np.ndarray] = {}
    for it, sha in zip(items, image_sha256):
        mp = (it.extra or {}).get("mask_path")
        if mp and (root / mp).exists():
            arrs[sha] = mask_grid_from_png(root / mp, grid)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(out)
    return len(arrs)


def load_mask_grids(path: str | Path) -> Dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}
