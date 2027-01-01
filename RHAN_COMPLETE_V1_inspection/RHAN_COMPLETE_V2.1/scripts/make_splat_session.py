#!/usr/bin/env python3
"""Show a splat scene trained by train_splats.py in the demo viewer.

The display copy is lighter than the trained scene: view-dependent colour is dropped and splats
further than --radius from the centre are left out (the camera distance in that frame is about 1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_demo_session import gate_board                                      # noqa: E402
from rhan.demo_viewer.viewer import export_viewer                             # noqa: E402
from rhan.session_schema import ObservedGeometry, Session, Uncertainty        # noqa: E402

KEEP = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def lighten_ply(source: Path, target: Path, radius: float):
    """Binary float32 PLY in, the KEEP columns of the splats within radius out."""
    with open(source, "rb") as f:
        names, count = [], 0
        for line in iter(f.readline, b""):
            words = line.decode("ascii").split()
            if words == ["end_header"]:
                break
            if words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words[:1] == ["property"]:
                if words[1] != "float":
                    raise ValueError("expected float properties only")
                names.append(words[2])
        data = np.fromfile(f, dtype="<f4", count=count * len(names))
    if data.size != count * len(names):
        raise ValueError("truncated PLY")
    data = data.reshape(count, len(names))
    near = np.linalg.norm(data[:, [names.index(n) for n in "xyz"]], axis=1) <= radius
    out = data[near][:, [names.index(n) for n in KEEP]]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(out)}",
              *[f"property float {n}" for n in KEEP], "end_header"]
    with open(target, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        out.astype("<f4").tofile(f)
    return len(out), count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="output folder of train_splats.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--radius", type=float, default=1.8)
    a = ap.parse_args(argv)
    run, out = Path(a.run).expanduser(), Path(a.out_dir).expanduser()
    report = json.loads((run / "report.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    shown, total = lighten_ply(run / "scene.ply", out / "scene.ply", a.radius)
    session = Session(
        session_id=f"splat-{run.name}", created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        observed_geometry=[ObservedGeometry(id="photos", format="splat", url="./scene.ply",
                                            provenance="FITTED_TO_PHOTOS")],
        uncertainty=Uncertainty(note=(
            f"Fitted to {report['photos_trained']} photos; {report['photos_held_out']} others were held back: "
            f"PSNR {report['psnr']:.1f} dB, SSIM {report['ssim']:.2f} (full scene). Places no photo saw are "
            f"not reliable. No real-world scale.")),
        gate_board=gate_board(),
        metadata={"counts_as_evidence": False, "splats_shown": shown, "splats_trained": total,
                  "subtitle": "A scene rebuilt from many photos.",
                  "view": {"radius": 1.6, "pitch": 0.22, "drop": 0.08, "ring": False}})
    export_viewer(session, out)
    print(f"wrote {out}: {shown} of {total} splats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
