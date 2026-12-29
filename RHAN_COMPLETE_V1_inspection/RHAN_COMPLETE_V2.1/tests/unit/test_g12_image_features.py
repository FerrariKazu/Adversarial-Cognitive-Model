"""WP12b frozen image features: stub backbone, DINOv2 wrapper, mask pooling, feature cache."""
from __future__ import annotations

import numpy as np
import pytest

from rhan.compositional.image_features import (DINOV2_B14_REVISION, FeatureCache, FrozenDinoV2Backbone,
                                                StubBackbone, extract_batch, extract_image_features,
                                                pool_mask_features)
from rhan.core.errors import ConfigError
from rhan.encoders import adapters as enc_adapters


def _img(h=64, w=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_stub_backbone_is_deterministic_shaped_and_refuses_bad_sizes():
    bb = StubBackbone(patch_size=16, dim=32, seed=1)
    img = _img()
    toks1, gh, gw = bb.encode([img, img])
    toks2, _, _ = StubBackbone(patch_size=16, dim=32, seed=1).encode([img, img])
    assert toks1.shape == (2, 16, 32) and (gh, gw) == (4, 4)
    assert toks1.dtype == np.float32
    assert np.array_equal(toks1, toks2) and np.array_equal(toks1[0], toks1[1])
    other = StubBackbone(patch_size=16, dim=32, seed=2).encode([img])[0]
    assert not np.allclose(toks1[0], other[0])
    with pytest.raises(ValueError):
        bb.encode([np.zeros((60, 64, 3), dtype=np.uint8)])
    with pytest.raises(ValueError):
        bb.encode([])


def test_mask_pooling_uses_patch_overlap_and_flags_low_or_empty_coverage():
    bb = StubBackbone(patch_size=16, dim=8, seed=3)
    img = _img()
    toks, gh, gw = bb.encode([img])
    full = np.zeros((64, 64), dtype=bool)
    full[16:48, 16:48] = True
    vec, cov, low = pool_mask_features(toks[0], gh, gw, full, bb.patch_size)
    assert vec.shape == (8,) and cov == pytest.approx(4.0) and low is False
    tiny = np.zeros((64, 64), dtype=bool)
    tiny[0:2, 0:2] = True
    vec2, cov2, low2 = pool_mask_features(toks[0], gh, gw, tiny, bb.patch_size)
    assert vec2.shape == (8,) and cov2 < 0.5 and low2 is True
    zero = np.zeros((64, 64), dtype=bool)
    v3, c3, l3 = pool_mask_features(toks[0], gh, gw, zero, bb.patch_size)
    assert np.all(v3 == 0) and c3 == 0.0 and l3 is True
    # pooling is deterministic and never reads ground-truth relations
    assert np.array_equal(vec, pool_mask_features(toks[0], gh, gw, full, bb.patch_size)[0])


def test_extract_image_features_and_batch_shapes_and_mask_validation():
    bb = StubBackbone(patch_size=16, dim=12, seed=4)
    img = _img()
    mask = np.zeros((64, 64), dtype=bool)
    mask[8:56, 8:56] = True
    res = extract_image_features(bb, img, [mask], min_coverage=0.5)
    assert res.grid == (4, 4) and res.patch_tokens.shape == (16, 12)
    assert len(res.objects) == 1
    o = res.objects[0]
    assert o.vector.shape == (12,) and o.box.shape == (7,) and o.coverage > 0 and o.low_coverage is False
    assert res.backbone == "stub" and res.resolution == (64, 64)
    with pytest.raises(ValueError):
        extract_image_features(bb, img, [np.ones((32, 32), dtype=bool)])
    batch = extract_batch(bb, [img, img], [[mask], [mask, mask]])
    assert [len(r.objects) for r in batch] == [1, 2]
    assert np.array_equal(batch[0].objects[0].vector, res.objects[0].vector)


def test_feature_cache_round_trip_and_key_depends_on_masks_revision_and_resolution(tmp_path):
    bb = StubBackbone()
    img = _img()
    m1 = np.zeros((64, 64), dtype=bool)
    m1[:32] = True
    m2 = np.zeros((64, 64), dtype=bool)
    m2[32:] = True
    res = extract_image_features(bb, img, [m1])
    cache = FeatureCache(tmp_path)
    k1 = cache.key(img, bb.name, bb.revision, (64, 64), masks=[m1])
    assert k1 == cache.key(img, bb.name, bb.revision, (64, 64), masks=[m1])
    assert k1 != cache.key(img, bb.name, bb.revision, (64, 64), masks=[m2])
    assert k1 != cache.key(img, bb.name, "other-revision", (64, 64), masks=[m1])
    assert k1 != cache.key(img, bb.name, bb.revision, (64, 64), masks=[m1], min_coverage=0.1)
    assert cache.get_result(k1) is None
    cache.put_result(k1, res)
    got = cache.get_result(k1)
    assert got is not None
    assert np.array_equal(got.patch_tokens, res.patch_tokens)
    assert np.array_equal(got.objects[0].vector, res.objects[0].vector)
    assert got.backbone == "stub" and got.revision == bb.revision
    assert got.resolution == (64, 64) and got.grid == (4, 4)
    assert got.objects[0].low_coverage is res.objects[0].low_coverage
    (tmp_path / (k1 + ".npz")).write_bytes(b"not an npz")
    assert cache.get_result(k1) is None


def test_dinov2_revision_is_pinned_and_bad_configuration_fails_closed():
    assert len(DINOV2_B14_REVISION) == 40
    assert all(ch in "0123456789abcdef" for ch in DINOV2_B14_REVISION)
    assert DINOV2_B14_REVISION == enc_adapters.DINOV2_B14_REVISION
    bb = FrozenDinoV2Backbone(weights_file="/nonexistent/weights.safetensors")
    assert bb.name == "dinov2-b14" and bb.revision == DINOV2_B14_REVISION and bb.patch_size == 14
    assert bb.dim is None, "construction is lazy: no weights are opened or downloaded before encode()"
    for bad in ("main", "", "0" * 39, "z" * 40, "0" * 41, "1" * 40,
                "ED25F3A31F01632728CABB09D1542F84AB7B0056"):
        with pytest.raises(ConfigError):
            FrozenDinoV2Backbone(revision=bad)
    with pytest.raises(ConfigError):
        FrozenDinoV2Backbone(image_size=225)


def test_dinov2_backbone_uses_the_project_adapter_frozen_and_preprocessed(monkeypatch):
    import torch

    calls = {}

    class FakeAdapter:
        dim = 6

        def tokens(self, x):
            calls["shape"] = tuple(x.shape)
            b = x.shape[0]
            mean = x.mean(dim=(1, 2, 3))
            return torch.zeros(b, 6), mean[:, None, None].repeat(1, 256, 6), []

    def fake_build(kind, cfg):
        calls["kind"] = kind
        calls["cfg"] = cfg
        return FakeAdapter()

    monkeypatch.setattr(enc_adapters, "build_encoder", fake_build)
    bb = FrozenDinoV2Backbone(image_size=224, weights_file="fake-weights.safetensors")
    imgs = [_img(64, 64, 0), _img(32, 48, 1)]
    toks, gh, gw = bb.encode(imgs)
    assert calls["kind"] == "dinov2-b14"
    assert calls["cfg"].weights_file == "fake-weights.safetensors"
    assert calls["cfg"].revision == DINOV2_B14_REVISION and calls["cfg"].image_size == 224
    assert calls["cfg"].preprocess == "resize_squash"
    assert calls["shape"] == (2, 3, 224, 224)
    assert toks.shape == (2, 256, 6) and toks.dtype == np.float32 and (gh, gw) == (16, 16)
    assert bb.dim == 6


def test_dinov2_requires_an_explicit_local_safetensors_file_and_valid_expected_hash():
    with pytest.raises(ConfigError):
        FrozenDinoV2Backbone().encode([_img()])
    with pytest.raises(ConfigError):
        FrozenDinoV2Backbone(weights_file="model.bin").encode([_img()])
    for bad in ("abc", "a" * 63, "a" * 65, "g" * 64, "A" * 64):
        with pytest.raises(ConfigError):
            FrozenDinoV2Backbone(weights_file="/tmp/model.safetensors", weights_sha256=bad)


def test_dinov2_records_adapter_hash_and_verifies_frozen_model(monkeypatch):
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 2)

    class FakeAdapter:
        dim = 6
        weights_sha256 = "b" * 64
        encoder_id = f"fake@{DINOV2_B14_REVISION[:12]}#{('b' * 64)[:12]}"

        def __init__(self):
            self.model = Model().eval()
            self.model.requires_grad_(False)

        def tokens(self, x):
            b = x.shape[0]
            return torch.zeros(b, 6), torch.zeros(b, 256, 6), []

    monkeypatch.setattr(enc_adapters, "build_encoder", lambda kind, cfg: FakeAdapter())
    bb = FrozenDinoV2Backbone(image_size=224, weights_file="fake.safetensors", weights_sha256="b" * 64)
    bb.encode([_img()])
    assert bb.loaded_weights_sha256 == "b" * 64
    assert bb.encoder_id == f"fake@{DINOV2_B14_REVISION[:12]}#{('b' * 64)[:12]}"
    info = bb.frozen_report()
    assert info["model_training"] is False and info["all_requires_grad_false"] is True
    assert info["n_trainable_params"] == 0 and info["n_params"] > 0
    assert info["weights_sha256"] == "b" * 64 and info["revision"] == DINOV2_B14_REVISION

    class TrainableAdapter(FakeAdapter):
        def __init__(self):
            super().__init__()
            self.model.lin.weight.requires_grad_(True)

    monkeypatch.setattr(enc_adapters, "build_encoder", lambda kind, cfg: TrainableAdapter())
    with pytest.raises(ConfigError):
        FrozenDinoV2Backbone(image_size=224, weights_file="fake.safetensors").encode([_img()])


def test_mask_pooling_maps_resized_input_masks_to_the_patch_grid():
    class ResizedGridBackbone:
        name = "dinov2-b14"
        revision = DINOV2_B14_REVISION
        patch_size = 14
        dim = 4
        loaded_weights_sha256 = ""

        def encode(self, images):
            # DINOv2 squashes the 96x96 input to 224x224, so the patch grid is 16x16.
            gh = gw = 224 // 14
            p = gh * gw
            toks = np.arange(p * 4, dtype=np.float32).reshape(p, 4)
            return np.repeat(toks[None, ...], len(images), axis=0), gh, gw

    img = np.zeros((96, 96, 3), dtype=np.uint8)
    full = np.ones((96, 96), dtype=bool)
    bb = ResizedGridBackbone()
    res = extract_image_features(bb, img, [full])
    assert res.grid == (16, 16) and res.patch_tokens.shape == (256, 4)
    # A full-image mask covers every one of the 256 patches, even though the raw image is 96x96.
    assert res.objects[0].coverage == pytest.approx(256.0)
    np.testing.assert_allclose(res.objects[0].vector, res.patch_tokens.mean(0), atol=1e-5)
    left_half = np.zeros((96, 96), dtype=bool)
    left_half[:, :48] = True
    res2 = extract_image_features(bb, img, [left_half])
    assert res2.objects[0].coverage == pytest.approx(128.0)
    expected = res2.patch_tokens.reshape(16, 16, 4)[:, :8].reshape(-1, 4).mean(0)
    np.testing.assert_allclose(res2.objects[0].vector, expected, atol=1e-5)


def test_feature_cache_key_and_serialization_bind_checkpoint_sha(tmp_path):
    bb = StubBackbone()
    img = _img()
    mask = np.zeros((64, 64), dtype=bool)
    mask[:32] = True
    res = extract_image_features(bb, img, [mask])
    res.weights_sha256 = "c" * 64
    cache = FeatureCache(tmp_path)
    k1 = cache.key(img, bb.name, bb.revision, (64, 64), masks=[mask], weights_sha256="c" * 64)
    k2 = cache.key(img, bb.name, bb.revision, (64, 64), masks=[mask], weights_sha256="d" * 64)
    assert k1 != k2
    cache.put_result(k1, res)
    got = FeatureCache(tmp_path).get_result(k1)
    assert got is not None and got.weights_sha256 == "c" * 64
    assert np.array_equal(got.objects[0].vector, res.objects[0].vector)