"""Extract frozen DINOv2 ViT-B/14 features for the R3c pilot images."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rhan_atlas.evaluation.image_conditioned_prior import GRID, _boxes
from rhan_atlas.perception.encoder import load_dinov2_vitb14, verify_dinov2_checkpoint

BASE = REPO_ROOT / "RHAN-ATLAS/14_VALIDATION"
ACQ = BASE / "G5_R3C_PILOT_ACQUISITION.json"
OUT_JSON = BASE / "G5_R3C_PILOT_FEATURES_MANIFEST.json"
FEATURE_ROOT = REPO_ROOT / "data/g5_development/features"
CHECKPOINT = REPO_ROOT / "checkpoints/dinov2_vitb14_pretrain.pth"
REPO = REPO_ROOT / ".cache/dinov2"
PREPROCESS = "resize-518-bicubic-center-crop-imagenet-normalize-v1"
LAYER = 12
SIZE = 518
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = SIZE / min(width, height)
    resized = image.resize(
        (max(SIZE, round(width * scale)), max(SIZE, round(height * scale))),
        Image.BICUBIC,
    )
    left = (resized.width - SIZE) // 2
    top = (resized.height - SIZE) // 2
    cropped = resized.crop((left, top, left + SIZE, top + SIZE))
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return (tensor - MEAN) / STD


def tile_pool(patch_grid: np.ndarray) -> np.ndarray:
    side, _, dim = patch_grid.shape
    rows = (np.arange(side) + 0.5) / side
    cols = (np.arange(side) + 0.5) / side
    out = np.zeros((GRID * GRID, dim), dtype=np.float32)
    for index, (x0, y0, x1, y1) in enumerate(_boxes()):
        mask = (
            (rows[:, None] >= y0)
            & (rows[:, None] < y1)
            & (cols[None, :] >= x0)
            & (cols[None, :] < x1)
        )
        if mask.any():
            out[index] = patch_grid[mask].mean(axis=0)
    return out


def main() -> int:
    checkpoint_sha = verify_dinov2_checkpoint(CHECKPOINT)
    acq = json.loads(ACQ.read_text())
    model = load_dinov2_vitb14(checkpoint_path=CHECKPOINT, repo_dir=REPO, device="cpu")
    torch.set_num_threads(4)

    records = []
    failures = []
    with torch.no_grad():
        for seq in acq["sequences"]:
            category = seq["category"]
            sequence_id = seq["sequence_id"]
            for r in seq["records"]:
                frame_id = r["frame_id"]
                source = REPO_ROOT / "data/g5_development/images" / category / sequence_id / f"{frame_id}.jpg"
                target = FEATURE_ROOT / category / sequence_id / f"{frame_id}.npz"
                if target.is_file():
                    digest = hashlib.sha256(target.read_bytes()).hexdigest()
                    records.append({
                        "category": category,
                        "sequence_id": sequence_id,
                        "split": "pilot",
                        "frame_id": frame_id,
                        "source_image_sha256": r.get("image_sha256"),
                        "feature_path": str(target.relative_to(REPO_ROOT)),
                        "feature_sha256": digest,
                        "cls_dim": 768,
                        "tile_shape": [64, 768],
                    })
                    print(f"{category:9s} {sequence_id:18s} {frame_id} (cached)")
                    continue
                if not source.is_file():
                    failures.append({"frame": frame_id, "reason": "missing image"})
                    continue
                image = preprocess(source)
                patch_tokens, cls_token = model.model.get_intermediate_layers(
                    image, n=(LAYER - 1,), reshape=False, return_class_token=True
                )[0]
                patches = patch_tokens[0].numpy().astype(np.float32)
                side = int(round(patches.shape[0] ** 0.5))
                if side * side != patches.shape[0]:
                    failures.append({"frame": frame_id, "reason": "non-square patch grid"})
                    continue
                grid = patches.reshape(side, side, patches.shape[1])
                tiles = tile_pool(grid)
                cls = cls_token[0].numpy().astype(np.float32)

                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_file():
                    np.savez_compressed(target, cls=cls.astype("<f4"), tile_features=tiles.astype("<f4"))
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                records.append({
                    "category": category,
                    "sequence_id": sequence_id,
                    "split": "pilot",
                    "frame_id": frame_id,
                    "source_image_sha256": r.get("image_sha256"),
                    "feature_path": str(target.relative_to(REPO_ROOT)),
                    "feature_sha256": digest,
                    "cls_dim": int(cls.shape[0]),
                    "tile_shape": list(tiles.shape),
                })
                print(f"{category:9s} {sequence_id:18s} {frame_id}")

    payload = {
        "schema": "rhan-atlas/g5-r3c-pilot-features/v1",
        "status": "DEVELOPMENT_ONLY",
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_path": str(CHECKPOINT.relative_to(REPO_ROOT)),
        "hub_repository": str(REPO.relative_to(REPO_ROOT)),
        "preprocessing": PREPROCESS,
        "layer_index": LAYER,
        "feature_spec": "cls (768,) and tile_features (64,768) in <f4, compressed npz",
        "records": records,
        "frame_count": len(records),
        "failed": failures,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT_JSON}: {len(records)} frames, {len(failures)} failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY