#!/usr/bin/env python3
"""G1 measurement: RHAN's frozen DINOv2 features against the Stage 0A reference pipeline.

Measures only. It freezes nothing and evaluates no gate. Calibration set: drawn from
``data/co3d/reference`` with a recorded seed and listed by hash (spec section 3).
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
from PIL import Image                                                           # noqa: E402


def pick(root: Path, seed: int, categories: int = 8, sequences: int = 2, frames: int = 4):
    rng = random.Random(seed)
    usable = {}
    for cat in sorted(p for p in root.iterdir() if p.is_dir()):
        seqs = [s for s in sorted(cat.iterdir()) if s.is_dir() and len(list(s.glob("*.jpg"))) >= frames]
        if len(seqs) >= sequences:
            usable[cat.name] = seqs
    chosen = []
    for cat in sorted(rng.sample(sorted(usable), categories)):
        for seq in sorted(rng.sample(usable[cat], sequences)):
            chosen += [(cat, seq.name, f) for f in sorted(rng.sample(sorted(seq.glob("*.jpg")), frames))]
    return chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True, help="the repository root that holds stage0a/ and data/")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    project = Path(a.project)
    sys.path.insert(0, str(project))
    import timm
    from stage0a.data import make_transform                   # the reference preprocessing itself

    from rhan.encoders.adapters import EncoderConfig, build_encoder
    from rhan.encoders.preprocess import load_and_hash, normalise

    chosen = pick(project / "data/co3d/reference", a.seed)
    weights_sha = hashlib.sha256(Path(a.weights).read_bytes()).hexdigest()
    reference = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                  img_size=224, dynamic_img_size=True,
                                  pretrained_cfg_overlay={"file": a.weights}).eval()
    adapter = build_encoder("dinov2-b14", EncoderConfig(weights_file=a.weights, weights_sha256=weights_sha,
                                                        preprocess="resize_crop", image_size=224))
    transform = make_transform(224)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def features(device):
        reference.to(device)
        adapter.to(device)
        ref, own, again = [], [], []
        with torch.inference_mode():
            for start in range(0, len(chosen), 8):
                paths = [c[2] for c in chosen[start:start + 8]]
                x_ref = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths]).to(device)
                x_own = torch.from_numpy(np.stack([load_and_hash(p, 224, "resize_crop")[0] for p in paths]))
                x_own = normalise(x_own).to(device)
                ref.append(reference(x_ref).float().cpu())
                own.append(adapter.tokens(x_own)[0].float().cpu())
                again.append(adapter.tokens(x_own)[0].float().cpu())
        unit = lambda t: torch.nn.functional.normalize(torch.cat(t), dim=1)
        return unit(ref), unit(own), unit(again)

    per_device = {d: features(d) for d in devices}
    worst = lambda x, y: float((x - y).abs().max())
    report = {"what": "G1 parity measurement; no threshold frozen, no gate evaluated",
              "seed": a.seed, "weights_file_sha256": weights_sha,
              "n_images": len(chosen), "n_categories": len({c[0] for c in chosen}),
              "n_sequences": len({(c[0], c[1]) for c in chosen}),
              "images": [{"category": c, "sequence": s, "file": f.name,
                          "sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for c, s, f in chosen],
              "torch": torch.__version__, "timm": timm.__version__, "proposed_tolerance": 1e-4,
              "same_device": {d: {"rhan_vs_reference": worst(r, o), "rhan_repeat": worst(o, g)}
                              for d, (r, o, g) in per_device.items()}}
    if "cuda" in per_device:
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_float32_vs_cpu_reference"] = worst(per_device["cpu"][0], per_device["cuda"][1])
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
