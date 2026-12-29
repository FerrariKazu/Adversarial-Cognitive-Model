import numpy as np
import tempfile
from pathlib import Path
from rhan.compositional.image_features import (
    StubBackbone, extract_image_features, FeatureCache, image_hash,
)


def test_stub_backbone_dense_output():
    bb = StubBackbone(patch_size=16, dim=32, seed=1)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    toks, gh, gw = bb.encode([img])
    assert toks.shape == (1, 4 * 4, 32)
    assert (gh, gw) == (4, 4)


def test_mask_pool_low_coverage_flag():
    bb = StubBackbone(patch_size=16, dim=16, seed=2)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[:2, :2] = True  # tiny coverage
    res = extract_image_features(bb, img, [mask])
    assert res.objects[0].low_coverage is True
    assert res.objects[0].vector.shape == (16,)


def test_cache_hit_identical():
    bb = StubBackbone(patch_size=16, dim=16, seed=3)
    img = (np.arange(64 * 64 * 3, dtype=np.uint8)).reshape(64, 64, 3)
    mask = np.ones((64, 64), dtype=bool)
    res = extract_image_features(bb, img, [mask])
    with tempfile.TemporaryDirectory() as d:
        cache = FeatureCache(d)
        key = cache.key(img, bb.name, bb.revision, (64, 64))
        cache.put_result(key, res)
        got = cache.get_result(bb.name, bb.revision, (64, 64), key, 1)
        assert got is not None
        assert np.array_equal(got.patch_tokens, res.patch_tokens)
        assert np.array_equal(got.objects[0].vector, res.objects[0].vector)
