#!/usr/bin/env python3
"""Owner-run Kaggle integration smoke test for the frozen DINOv2 feature path (WP12b).

Uses ONLY an explicitly supplied local ``.safetensors`` checkpoint.  It does not
download weights, does not use ``trust_remote_code``, and never claims evidence.
It records the checkpoint SHA-256 and pinned model revision, verifies that the
encoder is frozen, extracts real ViT-B/14 patch tokens, performs mask pooling on
generated toy scenes, reports feature dimensions and mask coverage, exercises
``FeatureCache`` persistence and reloading, and compares repeated extraction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(ROOT))

HARNESS = "g12-dinov2-smoke/1"


def _is_sha256_hex(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def validate_local_checkpoint(path: str, expected_sha256: str = "") -> Dict[str, Any]:
    """Fail closed unless ``path`` is an existing local .safetensors file; record its SHA-256."""
    from rhan.core.errors import ConfigError, IntegrityError
    from rhan.core.hashing import sha256_file

    p = Path(str(path))
    if not p.is_file():
        raise ConfigError(f"local checkpoint not found: {p}")
    if p.suffix.lower() != ".safetensors":
        raise ConfigError("the smoke test accepts only a local .safetensors checkpoint")
    if expected_sha256:
        if not _is_sha256_hex(expected_sha256):
            raise ConfigError("--weights-sha256 must be a 64-character hex digest")
    digest = sha256_file(p)
    if expected_sha256 and expected_sha256.lower() != digest:
        raise IntegrityError("checkpoint sha256 does not match --weights-sha256")
    return {
        "path": str(p.resolve()),
        "sha256": digest,
        "size_bytes": int(p.stat().st_size),
        "expected_sha256": expected_sha256.lower() if expected_sha256 else "",
        "expected_match": bool(not expected_sha256 or expected_sha256.lower() == digest),
    }


def _axis_check(backbone: Any) -> bool:
    from rhan.encoders.adapters import DINOV2_B14_REVISION
    rev = str(getattr(backbone, "revision", ""))
    return rev == DINOV2_B14_REVISION and len(rev) == 40


def run_smoke_with_backbone(backbone: Any, scenes: Sequence[Any], *, cache_dir: Any = None,
                            min_coverage: float = 0.5, expected_dim: Optional[int] = 768,
                            expected_grid: Optional[Sequence[int]] = None,
                            frozen_info: Optional[Dict[str, Any]] = None,
                            weights_sha256: str = "", expected_weights_sha256: str = "") -> Dict[str, Any]:
    """Run the integration checks against a supplied backbone (normally FrozenDinoV2Backbone)."""
    import numpy as np
    from rhan.compositional.image_features import FeatureCache, extract_image_features

    temp_cache = cache_dir is None
    cache_root = Path(cache_dir) if cache_dir is not None else Path(tempfile.mkdtemp(prefix="g12_dinov2_smoke_"))
    cache = FeatureCache(cache_root)

    first: List[Dict[str, Any]] = []
    objects: List[Dict[str, Any]] = []
    dims: set = set()
    grids: set = set()
    all_finite = True
    repeated_exact = True
    repeated_vectors_close = True
    repeated_max_diff = 0.0

    # --- first extraction and per-object mask pooling
    for scene in scenes:
        masks = [scene.masks[o.id] for o in scene.objects]
        res = extract_image_features(backbone, scene.image, masks, min_coverage=min_coverage)
        tokens = np.asarray(res.patch_tokens)
        all_finite = all_finite and bool(np.isfinite(tokens).all())
        dims.add(int(tokens.shape[1]))
        grids.add((int(res.grid[0]), int(res.grid[1])))
        for obj, of in zip(scene.objects, res.objects):
            vec = np.asarray(of.vector)
            norm = float(np.linalg.norm(vec))
            all_finite = all_finite and bool(np.isfinite(vec).all()) and np.isfinite(norm)
            objects.append({
                "scene_id": scene.scene_id,
                "object_id": obj.id,
                "vector_dim": int(vec.shape[0]),
                "vector_norm": norm,
                "coverage": float(of.coverage),
                "low_coverage": bool(of.low_coverage),
                "box": [float(x) for x in of.box],
                "grid_tokens": int(res.grid[0] * res.grid[1]),
            })
        first.append({"scene": scene, "masks": masks, "result": res})

    # --- repeated extraction consistency
    for item in first:
        scene = item["scene"]
        res = item["result"]
        res2 = extract_image_features(backbone, scene.image, item["masks"], min_coverage=min_coverage)
        t1, t2 = np.asarray(res.patch_tokens), np.asarray(res2.patch_tokens)
        if t1.shape != t2.shape:
            repeated_exact = False
            repeated_vectors_close = False
            repeated_max_diff = float("inf")
        else:
            diff = float(np.max(np.abs(t1 - t2))) if t1.size else 0.0
            repeated_max_diff = max(repeated_max_diff, diff)
            repeated_exact = repeated_exact and bool(np.array_equal(t1, t2))
        for a, b in zip(res.objects, res2.objects):
            va, vb = np.asarray(a.vector), np.asarray(b.vector)
            if va.shape != vb.shape:
                repeated_vectors_close = False
            else:
                repeated_vectors_close = repeated_vectors_close and bool(np.allclose(va, vb, atol=1e-6, rtol=1e-5))

    # --- FeatureCache serialization and reloading (new cache object reads from disk)
    cache_ok = True
    mask_aware = True
    weights_aware = True
    cache_entries: List[Dict[str, Any]] = []
    for item in first:
        scene, masks, res = item["scene"], item["masks"], item["result"]
        resolution = (int(scene.image.shape[0]), int(scene.image.shape[1]))
        key = cache.key(scene.image, backbone.name, backbone.revision, resolution, masks=masks,
                        min_coverage=min_coverage, weights_sha256=weights_sha256)
        cache.put_result(key, res)
        got = FeatureCache(cache_root).get_result(key)
        entry_ok = False
        if got is not None:
            try:
                entry_ok = bool(
                    np.array_equal(got.patch_tokens, res.patch_tokens)
                    and tuple(got.grid) == tuple(res.grid)
                    and tuple(got.resolution) == tuple(res.resolution)
                    and got.backbone == res.backbone and got.revision == res.revision
                    and got.weights_sha256 == weights_sha256
                    and len(got.objects) == len(res.objects)
                    and all(np.array_equal(a.vector, b.vector) and np.allclose(a.box, b.box, atol=1e-6)
                            and abs(float(a.coverage) - float(b.coverage)) <= 1e-6
                            and bool(a.low_coverage) == bool(b.low_coverage)
                            for a, b in zip(got.objects, res.objects)))
            except Exception:  # noqa: BLE001
                entry_ok = False
        cache_ok = cache_ok and entry_ok
        alt_masks = [np.logical_not(np.asarray(m, dtype=bool)) for m in masks]
        alt_mask_key = cache.key(scene.image, backbone.name, backbone.revision, resolution, masks=alt_masks,
                                 min_coverage=min_coverage, weights_sha256=weights_sha256)
        mask_aware = mask_aware and bool(alt_mask_key != key)
        alt_weight_key = cache.key(scene.image, backbone.name, backbone.revision, resolution, masks=masks,
                                   min_coverage=min_coverage, weights_sha256=weights_sha256 + "x")
        weights_aware = weights_aware and bool(alt_weight_key != key)
        cache_entries.append({"key_prefix": key[:16], "roundtrip_ok": bool(entry_ok)})

    covs = [row["coverage"] for row in objects]
    all_cov_in_range = all(0.0 <= row["coverage"] <= float(row["grid_tokens"]) + 1e-4
                           and np.isfinite(row["coverage"]) for row in objects)
    pooling_ok = bool(len(objects) > 0 and all(row["coverage"] > 0.0 for row in objects)
                      and all(row["vector_dim"] in dims for row in objects))
    dim_ok = bool(len(dims) == 1 and (expected_dim is None or next(iter(dims)) == int(expected_dim)))
    grid_ok = bool(len(grids) == 1 and (expected_grid is None or next(iter(grids)) == tuple(int(x) for x in expected_grid)))
    frozen_ok = bool(
        frozen_info is not None
        and frozen_info.get("model_training") is False
        and frozen_info.get("all_requires_grad_false") is True
        and int(frozen_info.get("n_trainable_params", -1)) == 0
    )
    sha_ok = _is_sha256_hex(weights_sha256)
    expected_sha_match = bool(not expected_weights_sha256 or expected_weights_sha256.lower() == weights_sha256.lower())
    backbone_sha_match = bool(str(getattr(backbone, "loaded_weights_sha256", "")) == str(weights_sha256))
    repeated_ok = bool(repeated_max_diff <= 1e-5 and repeated_vectors_close)

    checks = {
        "revision_is_pinned": bool(_axis_check(backbone)),
        "weights_sha256_recorded": sha_ok,
        "weights_sha256_expected_match": expected_sha_match,
        "backbone_weights_sha256_match": backbone_sha_match,
        "frozen_inference_verified": frozen_ok,
        "feature_dim_expected": dim_ok,
        "grid_expected": grid_ok,
        "feature_values_finite": bool(all_finite),
        "mask_pooling_ok": pooling_ok,
        "coverage_in_range": bool(all_cov_in_range),
        "feature_cache_roundtrip": bool(cache_ok),
        "feature_cache_mask_aware": bool(mask_aware),
        "feature_cache_weights_aware": bool(weights_aware),
        "repeated_extraction_consistent": repeated_ok,
    }
    report: Dict[str, Any] = {
        "harness": HARNESS,
        "status": "OWNER_EXECUTION_REQUIRED" if frozen_info is None else "INTEGRATION_SMOKE",
        "scope": "owner_gpu_integration_smoke",
        "counts_as_evidence": False,
        "threshold": None,
        "gate_status": "BLOCKED",
        "backbone": str(backbone.name),
        "model_revision": str(getattr(backbone, "revision", "")),
        "weights_sha256": str(weights_sha256),
        "weights_sha256_expected": str(expected_weights_sha256),
        "frozen_report": frozen_info,
        "n_scenes": int(len(scenes)),
        "feature_dim": int(next(iter(dims))) if len(dims) == 1 else None,
        "feature_dims_seen": sorted(int(x) for x in dims),
        "grid": list(next(iter(grids))) if len(grids) == 1 else None,
        "grids_seen": [list(g) for g in sorted(grids)],
        "resolution": [int(scenes[0].image.shape[0]), int(scenes[0].image.shape[1])] if scenes else None,
        "min_coverage": float(min_coverage),
        "coverage": {
            "n_objects": len(objects),
            "min": float(min(covs)) if covs else None,
            "max": float(max(covs)) if covs else None,
            "mean": float(sum(covs) / len(covs)) if covs else None,
            "n_low_coverage": int(sum(1 for row in objects if row["low_coverage"])),
        },
        "objects": objects,
        "repeated_extraction_exact": bool(repeated_exact),
        "repeated_extraction_max_abs_diff": float(repeated_max_diff) if repeated_max_diff != float("inf") else None,
        "feature_cache_entries": cache_entries,
        "feature_cache_root": str(cache_root) if cache_dir is not None else None,
        "cache_temp": bool(temp_cache),
        "checks": checks,
        "ok": bool(all(checks.values())),
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, help="path to an approved local .safetensors DINOv2 ViT-B/14 checkpoint")
    ap.add_argument("--weights-sha256", default="", help="optional expected SHA-256 to enforce")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (owner runs on a GPU if available)")
    ap.add_argument("--image-size", type=int, default=224, help="square model input size; must be a multiple of 14")
    ap.add_argument("--n-scenes", type=int, default=2, help="number of generated toy scenes")
    ap.add_argument("--min-coverage", type=float, default=0.5, help="low-coverage flag threshold in patches")
    ap.add_argument("--seed", type=int, default=7, help="toy scene generation seed")
    ap.add_argument("--cache-dir", default=None, help="optional persistent FeatureCache directory")
    ap.add_argument("--out", default=None, help="write the strict-JSON smoke report here")
    return ap


def _render(report: Dict[str, Any]) -> str:
    lines = [
        f"G12 DINOv2 integration smoke: {'OK' if report['ok'] else 'FAILED'} (scope=owner_gpu_integration_smoke, counts_as_evidence=False)",
        f"revision={report['model_revision']}  weights_sha256={report['weights_sha256'][:16]}...  device={report.get('device', '')}",
        f"feature_dim={report['feature_dim']}  grid={report['grid']}  scenes={report['n_scenes']}  objects={report['coverage']['n_objects']}",
        f"coverage: min={report['coverage']['min']} max={report['coverage']['max']} low={report['coverage']['n_low_coverage']}",
        f"repeated_extraction: exact={report['repeated_extraction_exact']} max_abs_diff={report['repeated_extraction_max_abs_diff']}",
        "checks: " + ", ".join(f"{k}={v}" for k, v in report["checks"].items()),
    ]
    if not report["ok"]:
        lines.append("failed checks: " + ", ".join(sorted(k for k, v in report["checks"].items() if not v)))
    lines.append("note: owner-executed integration smoke only; not evidence; G12 stays BLOCKED.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # Fail closed against accidental network access before importing any model code.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    ckpt = validate_local_checkpoint(args.weights, args.weights_sha256)
    import torch
    from rhan.compositional.generator import generate_toy_scenes
    from rhan.compositional.image_features import FrozenDinoV2Backbone
    from rhan.encoders.adapters import DINOV2_B14_REVISION

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 2
    elif device not in ("cpu", "cuda"):
        print("error: --device must be auto, cpu, or cuda", file=sys.stderr)
        return 2

    scenes = generate_toy_scenes(args.n_scenes, None, seed=args.seed, image_size=args.image_size,
                                 views_per_scene=1, n_objects_range=(4, 4))
    backbone = FrozenDinoV2Backbone(image_size=args.image_size, weights_file=ckpt["path"],
                                    weights_sha256=ckpt["sha256"], device=device)
    backbone._load()                                    # explicit owner-triggered load of the local file
    frozen_info = backbone.frozen_report()
    expected_grid = (args.image_size // 14, args.image_size // 14)
    report = run_smoke_with_backbone(
        backbone, scenes, cache_dir=args.cache_dir, min_coverage=args.min_coverage,
        expected_dim=768, expected_grid=expected_grid, frozen_info=frozen_info,
        weights_sha256=ckpt["sha256"], expected_weights_sha256=ckpt["expected_sha256"],
    )
    report.update({
        "checkpoint": ckpt["path"],
        "checkpoint_size_bytes": ckpt["size_bytes"],
        "checkpoint_sha256_expected": ckpt["expected_sha256"],
        "model_revision": DINOV2_B14_REVISION,
        "device": device,
        "image_size": int(args.image_size),
        "seed": int(args.seed),
    })
    if args.cache_dir is not None:
        report["feature_cache_root"] = str(Path(args.cache_dir).resolve())
    print(_render(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        print("wrote", out)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
