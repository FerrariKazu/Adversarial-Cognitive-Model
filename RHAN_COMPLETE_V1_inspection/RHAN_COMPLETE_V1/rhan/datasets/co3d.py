"""CO3D v2 adapter (read-only) and data audit.

Layout implemented (from the public facebookresearch/co3d README and dataset types; NOT yet run against a
real download — BLOCKERS B-003; ``audit_co3d`` is the first thing to run on Kaggle):

  <root>/<category>/frame_annotations.jgz     gzip(JSON list of FrameAnnotation)
  <root>/<category>/sequence_annotations.jgz  gzip(JSON list of SequenceAnnotation)
  <root>/<category>/<sequence>/images/frameNNNNNN.jpg
  <root>/<category>/<sequence>/masks/frameNNNNNN.png      (foreground probability/binary mask)
  <root>/<category>/set_lists/set_lists_*.json  {"train":[[seq,frame_number,path],...],"val":..,"test":..}

FrameAnnotation keys used: sequence_name, frame_number, frame_timestamp, image{path,size[h,w]},
mask{path,mass}, viewpoint{R(3x3), T(3), focal_length(2), principal_point(2), intrinsics_format}.
Camera convention: PyTorch3D row-vector (x_cam = x_world @ R + T) -> converted with CameraView.from_pytorch3d.

Rights: CO3D code is CC BY-NC 4.0; dataset terms must be confirmed from the dataset LICENSE (B-004).
Raw images are never copied or uploaded by this package.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import DataAuditError
from ..core.types import CameraView
from ..encoders.extract import ImageItem


@dataclass
class CO3DFrame:
    category: str
    sequence: str
    frame_number: int
    timestamp: float
    image_path: str            # relative to dataset root
    image_hw: Tuple[int, int]
    mask_path: Optional[str]
    mask_mass: Optional[float]
    camera: Optional[CameraView]
    raw_viewpoint_ok: bool = True


def _load_jgz(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


class CO3DAdapter:
    def __init__(self, root: str | Path, categories: Optional[Sequence[str]] = None):
        self.root = Path(root)
        if not self.root.exists():
            raise DataAuditError(f"CO3D root {root} does not exist")
        self.categories = list(categories) if categories else sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and (p / "frame_annotations.jgz").exists())

    def frames(self, category: str) -> List[CO3DFrame]:
        ann = _load_jgz(self.root / category / "frame_annotations.jgz")
        present_seqs = {p.name for p in (self.root / category).iterdir() if p.is_dir()}
        out = []
        for a in ann:
            if a["sequence_name"] not in present_seqs:
                continue
            vp = a.get("viewpoint") or {}
            cam, ok = None, True
            try:
                cam = CameraView.from_pytorch3d(vp["R"], vp["T"], vp.get("focal_length", (1, 1)), vp.get("principal_point", (0, 0)))
            except Exception:  # noqa: BLE001
                ok = False
            m = a.get("mask") or {}
            out.append(CO3DFrame(category, a["sequence_name"], int(a["frame_number"]), float(a.get("frame_timestamp", 0.0)),
                                 a["image"]["path"], tuple(a["image"].get("size", (0, 0))), m.get("path"), m.get("mass"),
                                 cam, ok))
        return out

    def sequence_meta(self, category: str) -> Dict[str, Dict[str, Any]]:
        p = self.root / category / "sequence_annotations.jgz"
        return {s["sequence_name"]: s for s in _load_jgz(p)} if p.exists() else {}

    def subsample(self, frames: List[CO3DFrame], per_sequence: int) -> List[CO3DFrame]:
        by: Dict[str, List[CO3DFrame]] = {}
        for f in frames:
            by.setdefault(f.sequence, []).append(f)
        out = []
        for s in sorted(by):
            fs = sorted(by[s], key=lambda f: f.frame_number)
            idx = np.unique(np.linspace(0, len(fs) - 1, min(per_sequence, len(fs))).round().astype(int))
            out.extend(fs[i] for i in idx)
        return out

    def image_items(self, frames: Sequence[CO3DFrame], class_index: Dict[str, int]) -> List[ImageItem]:
        return [ImageItem(f.image_path, f"{f.category}/{f.sequence}", f.frame_number, "co3d", f.camera,
                          class_index[f.category], {"mask_path": f.mask_path, "mask_mass": f.mask_mass, "ts": f.timestamp})
                for f in frames]


@dataclass
class AuditReport:
    ok: bool
    n_categories: int
    n_sequences: int
    n_frames: int
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    per_category: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def raise_if_bad(self):
        if not self.ok:
            raise DataAuditError("; ".join(self.issues[:5]))


def by_any_sequence(per_cat) -> bool:
    return any(v.get("sequences", 0) > 0 for v in per_cat.values())


def audit_co3d(root: str | Path, categories: Optional[Sequence[str]] = None, check_files_per_sequence: int = 2,
               min_frames_per_sequence: int = 20, max_sequences: Optional[int] = None) -> AuditReport:
    """G0 data audit: structure, camera validity, file presence (sampled), duplicate frame ids, tiny sequences."""
    issues: List[str] = []
    warns: List[str] = []
    try:
        ad = CO3DAdapter(root, categories)
    except DataAuditError as e:
        return AuditReport(False, 0, 0, 0, [str(e)])
    if not ad.categories:
        return AuditReport(False, 0, 0, 0, ["no category with frame_annotations.jgz found under root"])
    n_seq = n_fr = 0
    per_cat: Dict[str, Dict[str, int]] = {}
    for cat in ad.categories:
        try:
            frames = ad.frames(cat)
        except Exception as e:  # noqa: BLE001
            issues.append(f"{cat}: cannot parse frame_annotations.jgz ({e})")
            continue
        by: Dict[str, List[CO3DFrame]] = {}
        for f in frames:
            by.setdefault(f.sequence, []).append(f)
        per_cat[cat] = {"sequences": len(by), "frames": len(frames)}
        n_fr += len(frames)
        for k, (s, fs) in enumerate(sorted(by.items())):
            if max_sequences is not None and n_seq >= max_sequences:
                break
            n_seq += 1
            nums = [f.frame_number for f in fs]
            if len(set(nums)) != len(nums):
                issues.append(f"{cat}/{s}: duplicate frame numbers")
            if len(fs) < min_frames_per_sequence:
                warns.append(f"{cat}/{s}: only {len(fs)} frames")
            bad_cam = [f.frame_number for f in fs if f.camera is None]
            if bad_cam:
                issues.append(f"{cat}/{s}: {len(bad_cam)} frames without a valid viewpoint")
            for f in fs[:check_files_per_sequence]:
                if not (ad.root / f.image_path).exists():
                    issues.append(f"{cat}/{s}: missing image file {f.image_path}")
                if f.mask_path and not (ad.root / f.mask_path).exists():
                    warns.append(f"{cat}/{s}: missing mask file {f.mask_path}")
                if f.camera is not None:
                    R = f.camera.R
                    if abs(np.linalg.det(R) - 1) > 1e-2 or np.abs(R @ R.T - np.eye(3)).max() > 1e-2:
                        issues.append(f"{cat}/{s}: viewpoint R is not a rotation")
    if n_fr == 0 or not by_any_sequence(per_cat):                       # an empty dataset is not a valid one (a shard with only annotation stubs looks like this)
        issues.append("no frames found: every frame_annotations.jgz is empty, so there is nothing to train on (wrong or incomplete download?)")
    return AuditReport(not issues, len(ad.categories), n_seq, n_fr, issues, warns, per_cat)


# ------------------------------------------------------------------------------ fake tree for tests / smoke
def write_fake_co3d(root: str | Path, categories=("apple", "chair"), seqs: int = 3, frames: int = 6, size: int = 56) -> Path:
    """Create a tiny directory in the documented layout (PNG instead of JPG is fine for the adapter)."""
    from ..datasets.synthetic import _look_at_camera, render_png
    root = Path(root)
    for ci, cat in enumerate(categories):
        ann, sann = [], []
        for s in range(seqs):
            sname = f"{100 + s}_{ci}_{s}"
            sann.append({"sequence_name": sname, "category": cat, "viewpoint_quality_score": 0.9})
            for f in range(frames):
                rel = f"{cat}/{sname}/images/frame{f + 1:06d}.png"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(render_png(ci, s, f, size))
                mrel = f"{cat}/{sname}/masks/frame{f + 1:06d}.png"
                (root / mrel).parent.mkdir(parents=True, exist_ok=True)
                (root / mrel).write_bytes(render_png(0, 0, 0, size))
                cam = _look_at_camera(0.4 * f, 0.4)
                ann.append({"sequence_name": sname, "frame_number": f + 1, "frame_timestamp": f / 30.0,
                            "image": {"path": rel, "size": [size, size]}, "mask": {"path": mrel, "mass": 100.0},
                            "viewpoint": {"R": cam.R.T.tolist(), "T": cam.t.tolist(), "focal_length": [1.0, 1.0],
                                          "principal_point": [0.0, 0.0], "intrinsics_format": "ndc_isotropic"}})
        for name, obj in (("frame_annotations.jgz", [a for a in ann if "frame_number" in a]), ("sequence_annotations.jgz", sann)):
            p = root / cat / name
            p.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                json.dump(obj, fh)
    return root
