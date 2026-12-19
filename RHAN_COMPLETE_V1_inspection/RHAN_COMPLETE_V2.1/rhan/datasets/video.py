"""Generic temporal-video and multi-view manifest adapters.

* ``FrameFolderAdapter``: ``<root>/<sequence>/<frame files>`` with optional ``poses.json``
  ({"frame_name": {"R_wc":[9], "t_wc":[3]}}). Any temporal video dataset can be converted to this layout
  (frame extraction is dataset-specific and is documented, not automated, in docs/data_guides).
* ``MultiViewManifestAdapter``: reads a JSONL manifest (one frame per line) — the common target for
  uCO3D / MVImgNet conversion scripts; fields: path, sequence, frame, label, camera{R_wc,t_wc}.
  uCO3D and MVImgNet native layouts are NOT parsed directly (future extension; see LICENSE_AND_DATA_RIGHTS.md).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..core.types import CameraView
from ..encoders.extract import ImageItem

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FrameFolderAdapter:
    def __init__(self, root: str | Path, source_id: str = "video"):
        self.root, self.source_id = Path(root), source_id

    def items(self, label_of: Optional[Dict[str, int]] = None) -> List[ImageItem]:
        out: List[ImageItem] = []
        for sdir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            poses = {}
            if (sdir / "poses.json").exists():
                poses = json.loads((sdir / "poses.json").read_text(encoding="utf-8"))
            frames = sorted(f for f in sdir.iterdir() if f.suffix.lower() in IMG_EXT)
            for i, f in enumerate(frames):
                cam = None
                if f.name in poses:
                    cam = CameraView.from_matrices(poses[f.name]["R_wc"], poses[f.name]["t_wc"])
                out.append(ImageItem(str(f.relative_to(self.root)), sdir.name, i, self.source_id, cam,
                                     (label_of or {}).get(sdir.name)))
        return out


class MultiViewManifestAdapter:
    def __init__(self, manifest: str | Path, root: str | Path, source_id: str = "multiview"):
        self.manifest, self.root, self.source_id = Path(manifest), Path(root), source_id

    def items(self) -> List[ImageItem]:
        out = []
        for line in self.manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            cam = CameraView.from_matrices(d["camera"]["R_wc"], d["camera"]["t_wc"]) if d.get("camera") else None
            out.append(ImageItem(d["path"], d["sequence"], int(d["frame"]), self.source_id, cam, d.get("label"), d.get("extra", {})))
        return out


class ClassTreeAdapter:
    """``<root>/<class>/<sequence>/<frame>.<ext>`` -> items.  The class is the top-level folder name; sequences are the unit of independence.
    An optional ``poses.json`` inside a sequence folder (``{frame_file: {"R_wc":..., "t_wc":...}}``) supplies cameras."""

    def __init__(self, root: str | Path, source_id: str = "class-tree"):
        self.root, self.source_id = Path(root), source_id

    def class_names(self) -> List[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def items(self, max_sequences_per_class: int = 0) -> List[ImageItem]:
        names = self.class_names()
        out: List[ImageItem] = []
        for ci, cname in enumerate(names):
            seqs = sorted(p for p in (self.root / cname).iterdir() if p.is_dir())
            if max_sequences_per_class:
                seqs = seqs[:max_sequences_per_class]
            for sdir in seqs:
                poses = json.loads((sdir / "poses.json").read_text(encoding="utf-8")) if (sdir / "poses.json").exists() else {}
                frames = sorted(f for f in sdir.iterdir() if f.suffix.lower() in IMG_EXT)
                for i, f in enumerate(frames):
                    cam = CameraView.from_matrices(poses[f.name]["R_wc"], poses[f.name]["t_wc"]) if f.name in poses else None
                    out.append(ImageItem(str(f.relative_to(self.root)), f"{cname}/{sdir.name}", i, self.source_id, cam, ci))
        return out
