#!/usr/bin/env python3
"""Shrink a trained splat scene with SPARSE and score it on the photos held back from training.

SPARSE (Denninger, Muhle, Cremers; Apache-2.0) is run from an external checkout and is not vendored.
It sees only the training cameras. A naive cut (keep the largest, most opaque splats) is scored
beside it for comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rhan.reconstruction.colmap import read_model, to_viewer_frame          # noqa: E402
from train_splats import ssim                                               # noqa: E402

SPARSE_REVISION = "0bbd5b22ff121854c6ac777eaa4f9aad47224ff4"   # LDenninger/sparse-gs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="COLMAP scene the splats were trained on")
    ap.add_argument("--run", required=True, help="output folder of train_splats.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--keep", type=float, nargs="+", default=[0.5, 0.3, 0.1, 0.05])
    ap.add_argument("--holdout-every", type=int, default=8)
    ap.add_argument("--sparse-root", default="~/rhan_models/sparse_gs")
    a = ap.parse_args(argv)
    root = Path(a.sparse_root).expanduser()
    if SPARSE_REVISION not in (root / "code.revision").read_text():
        raise SystemExit(f"{root}: expected sparse-gs {SPARSE_REVISION}")
    sys.path.insert(0, str(root / "code"))
    import torch
    from sparse_gs.common import Cameras, Splats
    from sparse_gs.common.render import render
    from sparse_gs.modules import reduce_sparse

    data, run, out = (Path(p).expanduser() for p in (a.data, a.run, a.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    views, points, _ = read_model(data / "sparse/0")
    views, _ = to_viewer_frame(views, points)
    mats, Ks, images = [], [], []
    for v in views:
        image = np.asarray(Image.open(data / "images" / v["name"]).convert("RGB"))
        h, w = image.shape[:2]
        K = v["K"].copy()
        K[0] *= w / v["width"]
        K[1] *= h / v["height"]
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = v["R"], v["t"]
        mats.append(M)
        Ks.append(K)
        images.append(image)
    if len({i.shape for i in images}) != 1:
        raise SystemExit("all photos must have one size")
    h, w = images[0].shape[:2]
    cameras = Cameras(torch.tensor(np.stack(mats), dtype=torch.float32),
                      torch.tensor(np.stack(Ks), dtype=torch.float32), w, h)
    held = list(range(0, len(views), a.holdout_every))
    train = [i for i in range(len(views)) if i not in set(held)]
    train_cameras = Cameras(cameras.viewmats[train], cameras.Ks[train], w, h)
    test = cameras.to("cuda")

    def score(splats):
        psnr, sim = [], []
        with torch.no_grad():
            for i in held:
                image = render(splats, test[i])[0].permute(2, 0, 1)[None]
                target = torch.from_numpy(images[i].copy()).cuda().permute(2, 0, 1)[None].float() / 255
                psnr.append(-10 * np.log10(max(float(((image - target) ** 2).mean()), 1e-10)))
                sim.append(float(ssim(image, target)))
        return {"psnr": float(np.mean(psnr)), "ssim": float(np.mean(sim))}

    full = Splats.load(run / "scene.ply")
    rows = [{"method": "full", "keep": 1.0, "splats": full.num, **score(full.to("cuda"))}]
    print(rows[-1], flush=True)
    rank = torch.argsort(full.alphas.flatten() * full.scales_act.prod(-1) ** (1 / 3), descending=True)
    for keep in a.keep:
        reduced, record = reduce_sparse(full, keep, train_cameras, device="cuda")
        rows.append({"method": "sparse", "keep": keep, "splats": reduced.num,
                     "seconds": round(record.seconds, 1), **score(reduced)})
        print(rows[-1], flush=True)
        reduced.save(out / f"sparse_{round(keep * 100):02d}.ply")
        naive = full.subset(rank[:reduced.num]).to("cuda")
        rows.append({"method": "largest-and-opaque", "keep": keep, "splats": naive.num, **score(naive)})
        print(rows[-1], flush=True)
    (out / "report.json").write_text(json.dumps(
        {"what": "novel-view score on held-back photos; not a gate result", "sparse_revision": SPARSE_REVISION,
         "photos_held_out": len(held), "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
