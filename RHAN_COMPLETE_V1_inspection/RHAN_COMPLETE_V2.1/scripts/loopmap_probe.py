#!/usr/bin/env python3
"""Probe the LoopMap backend on a folder of images. Prints one JSON line."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=624)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--hub-id", default="facebook/loopmap")
    ap.add_argument("--revision", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memory-efficient", default="auto")
    a = ap.parse_args(argv)

    folder = Path(a.folder)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])[: a.n]

    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig

    cfg = LoopMapConfig(checkpoint=a.checkpoint, hub_id=a.hub_id, revision=a.revision,
                        device=a.device, memory_efficient=a.memory_efficient,
                        max_frames=min(a.n, a.max_frames), max_side=a.max_side)
    backend = LoopMapBackend(images=imgs, config=cfg)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    status = "ok"
    n_points = 0
    try:
        layer = backend.layer()
        n_points = 0 if layer is None else int(len(layer.points))
    except Exception as e:  # noqa: BLE001
        status = "error: %s" % type(e).__name__
    elapsed = time.perf_counter() - t0
    peak = 0
    if torch.cuda.is_available():
        peak = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
    out = {"frames": len(imgs), "size": a.max_side, "seconds": round(elapsed, 3),
           "peak_vram_mb": peak, "n_points": n_points, "status": status}
    print(json.dumps(out))
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())