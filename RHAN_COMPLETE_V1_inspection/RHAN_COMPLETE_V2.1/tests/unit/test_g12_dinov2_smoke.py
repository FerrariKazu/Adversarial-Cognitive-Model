"""WP12b owner-run DINOv2 integration smoke test: local-only checkpoint, hash, frozen checks, pooling, cache."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rhan.compositional.generator import generate_toy_scenes
from rhan.core.errors import ConfigError, IntegrityError


def _load_smoke_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "g12_dinov2_smoke.py"
    assert path.is_file(), "the Kaggle DINOv2 smoke script must exist"
    spec = importlib.util.spec_from_file_location("g12_dinov2_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_checkpoint_validation_accepts_only_local_safetensors_and_records_sha(tmp_path):
    mod = _load_smoke_module()
    p = tmp_path / "approved.safetensors"
    data = b"not real weights; only a hash fixture"
    p.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    info = mod.validate_local_checkpoint(str(p), expected_sha256="")
    assert info["sha256"] == digest and info["path"] == str(p.resolve())
    assert info["size_bytes"] == len(data) and info["expected_match"] is True
    info2 = mod.validate_local_checkpoint(str(p), expected_sha256=digest)
    assert info2["sha256"] == digest and info2["expected_match"] is True
    with pytest.raises(IntegrityError):
        mod.validate_local_checkpoint(str(p), expected_sha256="0" * 64)
    with pytest.raises(ConfigError):
        mod.validate_local_checkpoint(str(p), expected_sha256="not-a-sha")
    with pytest.raises(ConfigError):
        mod.validate_local_checkpoint(str(tmp_path / "missing.safetensors"))
    bad = tmp_path / "model.bin"
    bad.write_bytes(data)
    with pytest.raises(ConfigError):
        mod.validate_local_checkpoint(str(bad))


class _FakeDino:
    """Deterministic DINOv2-shaped backbone (no weights, no network) for smoke-check plumbing tests."""

    name = "dinov2-b14"
    patch_size = 14
    dim = 768
    loaded_weights_sha256 = "a" * 64

    def __init__(self):
        from rhan.encoders.adapters import DINOV2_B14_REVISION
        self.revision = DINOV2_B14_REVISION

    def encode(self, images):
        h, w = images[0].shape[:2]
        gh, gw = h // self.patch_size, w // self.patch_size
        p = gh * gw
        base = (np.arange(p, dtype=np.float32)[:, None] * 0.001
                + np.arange(self.dim, dtype=np.float32)[None, :] * 0.002)
        return np.repeat(base[None, ...], len(images), axis=0).astype(np.float32), gh, gw


def test_smoke_runner_checks_actual_shapes_pooling_coverage_repeat_and_cache_roundtrip(tmp_path):
    mod = _load_smoke_module()
    scenes = generate_toy_scenes(2, None, seed=7, image_size=224, views_per_scene=1,
                                 n_objects_range=(4, 4))
    bb = _FakeDino()
    frozen_info = {"model_training": False, "all_requires_grad_false": True,
                   "n_trainable_params": 0, "n_params": 100}
    report = mod.run_smoke_with_backbone(
        bb, scenes, cache_dir=tmp_path / "cache", min_coverage=0.5,
        expected_dim=768, expected_grid=(16, 16), frozen_info=frozen_info,
        weights_sha256="a" * 64, expected_weights_sha256="a" * 64)
    assert report["ok"] is True, report["checks"]
    assert report["feature_dim"] == 768
    assert report["grid"] == [16, 16]
    assert report["n_scenes"] == 2
    assert report["weights_sha256"] == "a" * 64
    assert report["model_revision"] == bb.revision
    assert report["checks"]["frozen_inference_verified"] is True
    assert report["checks"]["mask_pooling_ok"] is True
    assert report["checks"]["coverage_in_range"] is True
    assert report["checks"]["feature_cache_roundtrip"] is True
    assert report["checks"]["feature_cache_mask_aware"] is True
    assert report["checks"]["feature_cache_weights_aware"] is True
    assert report["checks"]["repeated_extraction_consistent"] is True
    assert report["repeated_extraction_max_abs_diff"] == 0.0
    assert report["repeated_extraction_exact"] is True
    assert len(report["objects"]) == 8
    for row in report["objects"]:
        assert row["vector_dim"] == 768 and row["coverage"] > 0
        assert row["coverage"] <= 256.0 + 1e-4
        assert row["low_coverage"] is (row["coverage"] < 0.5)
    # Raised object scales make every object cover at least four DINOv2 patches.
    assert report["coverage"]["n_low_coverage"] == 0
    assert report["ok"] is True


def test_smoke_runner_fails_closed_on_wrong_dimension_or_unfrozen_check() -> None:
    mod = _load_smoke_module()
    scenes = generate_toy_scenes(1, None, seed=7, image_size=224, views_per_scene=1,
                                 n_objects_range=(2, 2))
    bb = _FakeDino()
    frozen_bad = {"model_training": True, "all_requires_grad_false": False,
                  "n_trainable_params": 5, "n_params": 10}
    report = mod.run_smoke_with_backbone(
        bb, scenes, cache_dir=None, min_coverage=0.5,
        expected_dim=16, expected_grid=(16, 16), frozen_info=frozen_bad,
        weights_sha256="a" * 64, expected_weights_sha256="b" * 64)
    assert report["ok"] is False
    assert report["checks"]["feature_dim_expected"] is False
    assert report["checks"]["frozen_inference_verified"] is False
    assert report["checks"]["weights_sha256_expected_match"] is False
