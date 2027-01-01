#!/usr/bin/env python3
"""Gaussian splats from several real photos (COLMAP poses), scored on photos held back from training.

Run with an environment that has torch and gsplat:
  python scripts/train_splats.py --data SCENE --out-dir OUT        # SCENE has images/ and sparse/0/
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
import torch.nn.functional as F                                                 # noqa: E402
from PIL import Image                                                           # noqa: E402
from scipy.spatial import cKDTree                                               # noqa: E402

from rhan.reconstruction.colmap import read_model, to_viewer_frame              # noqa: E402

C0 = 0.28209479177387814


def ssim(a, b):
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = torch.exp(-x ** 2 / 4.5)
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    blur = lambda t: F.conv2d(t, window, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    va, vb, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    return (((2 * mu_a * mu_b + 1e-4) * (2 * cov + 9e-4)) /
            ((mu_a ** 2 + mu_b ** 2 + 1e-4) * (va + vb + 9e-4))).mean()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--holdout-every", type=int, default=8)
    ap.add_argument("--max-splats", type=int, default=1_200_000, help="stop adding splats here (8 GB GPU)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    from gsplat import DefaultStrategy, export_splats, rasterization

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    data, out, device = Path(a.data), Path(a.out_dir), "cuda"
    out.mkdir(parents=True, exist_ok=True)
    views, points, colours = read_model(data / "sparse/0")
    views, points = to_viewer_frame(views, points)
    images = []
    for v in views:
        image = np.asarray(Image.open(data / "images" / v["name"]).convert("RGB"))
        h, w = image.shape[:2]
        v["K"][0] *= w / v["width"]
        v["K"][1] *= h / v["height"]
        v["width"], v["height"] = w, h
        images.append(torch.from_numpy(image.copy()))
    held = list(range(0, len(views), a.holdout_every))
    train = [i for i in range(len(views)) if i not in set(held)]

    nearest = cKDTree(points).query(points, k=4)[0][:, 1:].mean(1).clip(1e-6)
    n = len(points)
    init = {
        "means": torch.tensor(points), "scales": torch.tensor(np.log(nearest))[:, None].repeat(1, 3),
        "quats": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1), "opacities": torch.full((n,), float(np.log(0.1 / 0.9))),
        "sh0": torch.tensor((colours / 255.0 - 0.5) / C0)[:, None], "shN": torch.zeros(n, 15, 3)}
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.float()) for k, v in init.items()}).to(device)
    extent = 1.1
    rates = {"means": 1.6e-4 * extent, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimisers = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in rates.items()}
    decay = torch.optim.lr_scheduler.ExponentialLR(optimisers["means"], 0.01 ** (1 / a.steps))
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=a.steps // 2, reset_every=3000)
    state = strategy.initialize_state(scene_scale=extent)

    def render(i, degree):
        v = views[i]
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = v["R"], v["t"]
        image, _, info = rasterization(
            params["means"], params["quats"], params["scales"].exp(), params["opacities"].sigmoid(),
            torch.cat([params["sh0"], params["shN"]], 1), torch.tensor(view, dtype=torch.float32, device=device)[None],
            torch.tensor(v["K"], dtype=torch.float32, device=device)[None], v["width"], v["height"],
            sh_degree=degree, packed=False)
        return image[0].permute(2, 0, 1)[None], info

    started, order = time.time(), []
    for step in range(a.steps):
        if not order:
            order = list(rng.permutation(train))
        i = int(order.pop())
        target = images[i].to(device).permute(2, 0, 1)[None].float() / 255
        image, info = render(i, min(3, step // 1000))
        loss = 0.8 * (image - target).abs().mean() + 0.2 * (1 - ssim(image, target))
        growing = len(params["means"]) < a.max_splats
        if growing:
            strategy.step_pre_backward(params, optimisers, state, step, info)
        loss.backward()
        for optimiser in optimisers.values():
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
        decay.step()
        if growing:
            strategy.step_post_backward(params, optimisers, state, step, info, packed=False)
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} splats {len(params['means'])} "
                  f"({time.time() - started:.0f}s)", flush=True)

    scores = []
    with torch.no_grad():
        for i in held:
            target = images[i].to(device).permute(2, 0, 1)[None].float() / 255
            image = render(i, 3)[0].clamp(0, 1)
            mse = float(((image - target) ** 2).mean())
            scores.append({"view": views[i]["name"], "psnr": -10 * np.log10(max(mse, 1e-10)),
                           "ssim": float(ssim(image, target))})
            if len(scores) == 1:
                pair = torch.cat([target, image], 3)[0].permute(1, 2, 0).cpu().numpy()
                Image.fromarray((pair * 255).astype(np.uint8)).save(out / "heldout_example.jpg", quality=92)
        report = {"what": "novel-view score on photos held back from training; not a gate result",
                  "photos_trained": len(train), "photos_held_out": len(held), "steps": a.steps,
                  "splats": len(params["means"]), "seconds": round(time.time() - started),
                  "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20),
                  "psnr": float(np.mean([s["psnr"] for s in scores])),
                  "ssim": float(np.mean([s["ssim"] for s in scores])), "views": scores}
        export_splats(params["means"], params["scales"], params["quats"], params["opacities"],
                      params["sh0"], params["shN"], format="ply", save_to=str(out / "scene.ply"))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "views"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
