#!/usr/bin/env python3
"""Record one DEV-eval episode of a finished run and export the static 3D replay page.

    python scripts/make_replay.py <run_dir> <out_dir> [--key SEQ] [--geometry synthetic|none|ply:PATH|colmap:DIR] [--budget 5]

The page works by double-click (``<out_dir>/index.html``).  It is a REPLAY of what the system did; geometry is decoration (see rhan/replay/geometry.py)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhan.api.replay import drive                               # noqa: E402
from rhan.orchestration.evaluate import dev_replay              # noqa: E402
from rhan.replay import (ColmapBackend, NullBackend, PlyBackend, SyntheticBackend, build_replay, export_viewer)   # noqa: E402
try:
    from rhan.geometry import LoopMapBackend  # noqa: E402
except Exception:  # noqa: BLE001
    LoopMapBackend = None  # noqa: N816


def backend(spec: str):
    if spec == "none":
        return NullBackend()
    if spec == "synthetic":
        return SyntheticBackend()
    if spec.startswith("ply:"):
        return PlyBackend(spec[4:])
    if spec.startswith("colmap:"):
        return ColmapBackend(spec[7:])
    if spec.startswith("loopmap:"):
        if LoopMapBackend is None:
            raise SystemExit("loopmap backend unavailable: install loopmap")
        return LoopMapBackend(image_dir=spec[8:])
    if spec == "loopmap":
        if LoopMapBackend is None:
            raise SystemExit("loopmap backend unavailable: install loopmap")
        raise SystemExit("--geometry loopmap requires a folder: use loopmap:DIR")
    raise SystemExit(f"unknown --geometry {spec!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--key", default=None)
    ap.add_argument("--geometry", default="synthetic")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--max-views", type=int, default=6)
    ap.add_argument("--title", default="RHAN replay")
    a = ap.parse_args(argv)
    dr = dev_replay(a.run_dir, n_sequences=3, budget=a.budget, max_views=a.max_views)
    key = a.key or dr.keys[0]
    res = drive(dr.system, dr.world(key), "plan", session_id=f"replay/{key}")
    doc = build_replay(res.session, res.decision, title=a.title, geometry=backend(a.geometry), budget=a.budget, scope=getattr(dr.setup, "scope", "development") or "development",
                       note=f"stop reason: {res.stop_reason}")
    print("wrote", export_viewer(doc, a.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
