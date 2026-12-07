"""Synthetic fixtures with CO3D-like structure (multi-view sequences, camera sweep, masks, occlusion,
temporally correlated noise) plus multi-object tracking scenes and tiny renderable PNG images.

Purpose: CPU tests, smoke runs and plumbing demonstrations.  Results on these data validate *code
paths and invariants only* — never scientific claims about real images.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from PIL import Image

from ..core.hashing import sha256_bytes
from ..core.seed import derive_seed
from ..core.types import CameraView, ClassSpace


def _look_at_camera(az: float, el: float, dist: float = 3.0) -> CameraView:
    c = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = -c / np.linalg.norm(c)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return CameraView.from_matrices(R, -R @ c)


@dataclass
class SyntheticMV:
    classes: ClassSpace
    dim: int
    side: int
    cls: np.ndarray                 # (N,D)
    pmean: np.ndarray               # (N,D)
    patches: np.ndarray             # (N,P,D)
    mask: np.ndarray                # (N,side,side) ground-truth object mask (patch grid)
    labels: np.ndarray              # (N,)
    seq_ids: List[str]
    frame_ids: np.ndarray
    instance_ids: List[str]
    cameras: List[CameraView]
    visibility: np.ndarray          # (N,) visible fraction of the object
    quality: np.ndarray             # (N,) image-quality proxy in [0.3,1]
    boxes: np.ndarray               # (N,4) normalised xyxy
    image_ids: List[str]            # synthetic "image bytes" digest per frame
    seq_index: Dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def grid_feats(self) -> np.ndarray:
        s = self.side // 2
        P = self.patches.reshape(len(self), s, 2, s, 2, self.dim).mean((2, 4))
        return P.reshape(len(self), s * s, self.dim)

    def sequences(self) -> List[str]:
        return sorted(self.seq_index)


def make_multiview_dataset(n_classes: int = 6, seqs_per_class: int = 8, frames: int = 12, dim: int = 32, side: int = 8,
                           seed: int = 0, class_sep: float = 1.6, inst_sigma: float = 0.6, view_scale: float = 0.5,
                           noise_sigma: float = 0.8, temporal_rho: float = 0.7, bg_scale: float = 0.6,
                           cls_obj_weight: float = 0.45) -> SyntheticMV:
    """``cls_obj_weight``: share of the global (CLS-like) descriptor carried by the object signal; the rest is
    per-sequence background nuisance.  Mask-pooled features therefore beat global ones by construction —
    a *designed* property of this fixture, not an empirical finding about real images."""
    rng = np.random.default_rng(derive_seed("synthetic-mv", seed))
    classes = ClassSpace(tuple(f"class_{i}" for i in range(n_classes)))
    mu = rng.normal(0, 1, (n_classes, dim)) * class_sep / math.sqrt(dim) * math.sqrt(dim) / 2
    mu = mu / np.linalg.norm(mu, axis=1, keepdims=True) * class_sep * math.sqrt(dim) / 2
    W = rng.normal(0, 1, (dim, 4)) * view_scale
    bg_tex = rng.normal(0, 1, (side * side, dim)) * bg_scale / 2
    P = side * side
    yy, xx = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side), indexing="ij")
    out = {k: [] for k in ("cls", "pmean", "patches", "mask", "labels", "seq", "frame", "inst", "cam", "vis", "q", "box", "img")}
    for c in range(n_classes):
        for s in range(seqs_per_class):
            sid = f"seq_{c}_{s}"
            delta = rng.normal(0, inst_sigma, dim)
            bg_off = rng.normal(0, bg_scale, dim)
            az0, el = rng.uniform(0, 2 * np.pi), rng.uniform(0.15, 0.7)
            e_prev = np.zeros(dim)
            cx, cy = 0.5 + rng.uniform(-0.1, 0.1), 0.5 + rng.uniform(-0.1, 0.1)
            for f in range(frames):
                az = az0 + f * (2 * np.pi / 40)
                cam = _look_at_camera(az, el)
                q = float(rng.uniform(0.35, 1.0))
                vis = float(np.clip(rng.beta(6, 1.5), 0.2, 1.0))
                e = temporal_rho * e_prev + math.sqrt(1 - temporal_rho ** 2) * rng.normal(0, 1, dim)
                e_prev = e
                view = W @ np.array([np.cos(az), np.sin(az), el, 1.0])
                sig = (0.4 + 0.6 * vis) * (mu[c] + delta) + view
                cx += rng.normal(0, 0.02)
                cy += rng.normal(0, 0.02)
                r = 0.28 + 0.06 * rng.uniform()
                m = (((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.8)) ** 2 < 1.0).astype(np.float32)
                if m.sum() < 3:
                    m[side // 2, side // 2] = 1.0
                tok = m.reshape(-1, 1) * sig[None] + (1 - m.reshape(-1, 1)) * (bg_tex + bg_off[None])
                tok = tok + rng.normal(0, noise_sigma / math.sqrt(q), (P, dim)) * 0.5 + (e * noise_sigma / math.sqrt(q))[None] * 0.5
                pm = tok.mean(0)
                w = cls_obj_weight
                cls = w * sig + (1 - w) * (bg_off + bg_tex.mean(0)) + e * noise_sigma / math.sqrt(q) * 0.5
                ys, xs = np.where(m > 0)
                box = [xs.min() / side, ys.min() / side, (xs.max() + 1) / side, (ys.max() + 1) / side]
                for k, v in (("cls", cls), ("pmean", pm), ("patches", tok), ("mask", m), ("labels", c), ("seq", sid),
                             ("frame", f), ("inst", f"inst_{c}_{s}"), ("cam", cam), ("vis", vis), ("q", q), ("box", box),
                             ("img", sha256_bytes(f"{sid}|{f}|{seed}".encode()))):
                    out[k].append(v)
    seq_index: Dict[str, List[int]] = {}
    for i, s in enumerate(out["seq"]):
        seq_index.setdefault(s, []).append(i)
    return SyntheticMV(classes, dim, side, np.asarray(out["cls"], np.float32), np.asarray(out["pmean"], np.float32),
                       np.asarray(out["patches"], np.float32), np.asarray(out["mask"], np.float32),
                       np.asarray(out["labels"], np.int64), out["seq"], np.asarray(out["frame"], np.int64), out["inst"],
                       out["cam"], np.asarray(out["vis"], np.float32), np.asarray(out["q"], np.float32),
                       np.asarray(out["box"], np.float32), out["img"], {k: np.asarray(v) for k, v in seq_index.items()})


# ------------------------------------------------------------------------------------------ tracking scenes
@dataclass
class TrackingScenes:
    dim: int
    side: int
    patches: np.ndarray        # (S,T,P,D)
    masks: np.ndarray          # (S,T,K,side,side) VISIBLE object masks (after occlusion)
    full_masks: np.ndarray     # (S,T,K,side,side) un-occluded masks
    ids: np.ndarray            # (S,K) persistent identity (global)
    visibility: np.ndarray     # (S,T,K)
    boxes: np.ndarray          # (S,T,K,4)
    appearance: np.ndarray     # (S,K,D)


def make_tracking_scenes(n_scenes: int = 8, T: int = 10, K: int = 3, dim: int = 32, side: int = 8, seed: int = 0,
                         noise: float = 0.3, speed: float = 0.06, radius: float = 0.16, n_prototypes: int = 0,
                         proto_jitter: float = 0.35) -> TrackingScenes:
    """``n_prototypes>0``: object appearances are drawn (distinct within a scene) from a shared prototype set plus
    jitter, so appearance statistics are shared across scenes (like real feature manifolds). 0 = every object gets an
    independent random appearance (hard for reconstruction-based slot learning because nothing is shared)."""
    rng = np.random.default_rng(derive_seed("synthetic-track", seed))
    yy, xx = np.meshgrid((np.arange(side) + 0.5) / side, (np.arange(side) + 0.5) / side, indexing="ij")
    P = side * side
    patches = np.zeros((n_scenes, T, P, dim), np.float32)
    masks = np.zeros((n_scenes, T, K, side, side), np.float32)
    full = np.zeros_like(masks)
    vis = np.zeros((n_scenes, T, K), np.float32)
    boxes = np.zeros((n_scenes, T, K, 4), np.float32)
    if n_prototypes > 0:
        protos = rng.normal(0, 1, (n_prototypes, dim)).astype(np.float32) * 1.5
        pick = np.stack([rng.choice(n_prototypes, K, replace=False) for _ in range(n_scenes)])
        app = (protos[pick] + proto_jitter * rng.normal(0, 1, (n_scenes, K, dim))).astype(np.float32)
    else:
        app = rng.normal(0, 1, (n_scenes, K, dim)).astype(np.float32) * 1.5
    ids = np.arange(n_scenes * K).reshape(n_scenes, K)
    bg = rng.normal(0, 0.4, (n_scenes, P, dim)).astype(np.float32)
    for s in range(n_scenes):
        pos = rng.uniform(0.2, 0.8, (K, 2))
        vel = rng.normal(0, speed, (K, 2))
        for t in range(T):
            pos = pos + vel
            for k in range(K):
                for ax in (0, 1):
                    if pos[k, ax] < 0.1 or pos[k, ax] > 0.9:
                        vel[k, ax] *= -1
                        pos[k, ax] = np.clip(pos[k, ax], 0.1, 0.9)
            owner = -np.ones((side, side), np.int64)
            for k in range(K):                       # depth order: later k is in front
                m = ((xx - pos[k, 0]) ** 2 + (yy - pos[k, 1]) ** 2 < radius ** 2)
                full[s, t, k] = m
                owner[m] = k
            tok = bg[s].copy().reshape(side, side, dim)
            for k in range(K):
                vm = owner == k
                masks[s, t, k] = vm
                vis[s, t, k] = vm.sum() / max(full[s, t, k].sum(), 1)
                tok[vm] = app[s, k]
                ys, xs = np.where(full[s, t, k] > 0)
                if len(xs):
                    boxes[s, t, k] = [xs.min() / side, ys.min() / side, (xs.max() + 1) / side, (ys.max() + 1) / side]
            patches[s, t] = tok.reshape(P, dim) + rng.normal(0, noise, (P, dim))
    return TrackingScenes(dim, side, patches, masks, full, ids, vis, boxes, app)


# ------------------------------------------------------------------------------------------ renderable images
def render_png(label: int, seq: int, frame: int, size: int = 56, seed: int = 0) -> bytes:
    """Tiny deterministic RGB image whose colour/stripe pattern depends on the class (for pipeline tests)."""
    rng = np.random.default_rng(derive_seed("png", seed, label, seq, frame))
    base = np.array([(37 * label + 60) % 256, (91 * label + 30) % 256, (53 * label + 120) % 256], np.float32)
    img = np.ones((size, size, 3), np.float32) * base
    xs = (np.arange(size) + frame * 3) % 14
    img[:, xs < 5] *= 0.6
    img += rng.normal(0, 12, img.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def write_png_dataset(root, n_classes: int = 3, seqs: int = 3, frames: int = 4, size: int = 56, seed: int = 0):
    """Write a tiny PNG tree and return a list of ImageItem for extraction tests."""
    from pathlib import Path
    from ..encoders.extract import ImageItem
    root = Path(root)
    items = []
    for c in range(n_classes):
        for s in range(seqs):
            for f in range(frames):
                rel = f"class_{c}/seq_{s}/frame{f:04d}.png"
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(render_png(c, s, f, size, seed))
                items.append(ImageItem(rel, f"class_{c}/seq_{s}", f, "synthetic-png", _look_at_camera(0.3 * f, 0.4), c))
    return items
