"""Encoders, preprocessing, feature store, resumable extraction (CPU, stand-in encoder)."""
import json

import numpy as np
import pytest
import torch

from rhan.core.errors import IntegrityError
from rhan.core.hashing import sha256_bytes
from rhan.datasets.synthetic import write_png_dataset
from rhan.encoders import (EncoderConfig, FeatureStoreReader, LicenseReviewRequired, RandomProjectionAdapter,
                           build_encoder, extract_features)
from rhan.encoders.preprocess import load_and_hash, preprocess_image, decode_bytes
from rhan.training.session import SessionManager


@pytest.fixture()
def png_tree(tmp_path):
    items = write_png_dataset(tmp_path / "imgs", n_classes=3, seqs=2, frames=4, size=56)
    return tmp_path / "imgs", items


def test_dinov3_and_vjepa_refuse_without_licence_review():
    with pytest.raises(LicenseReviewRequired):
        build_encoder("dinov3")
    with pytest.raises(LicenseReviewRequired):
        build_encoder("vjepa2.1")
    with pytest.raises(NotImplementedError):                       # even with acknowledgement: slot only
        build_encoder("vjepa2.1", EncoderConfig(license_acknowledged=True))


def test_preprocess_modes_shapes_and_range():
    im = decode_bytes(__import__("rhan.datasets.synthetic", fromlist=["render_png"]).render_png(1, 0, 0, 80))
    for mode in ("resize_squash", "resize_crop", "letterbox"):
        a = preprocess_image(im, 56, mode)
        assert a.shape == (3, 56, 56) and a.dtype == np.float32
        assert 0.0 <= a.min() and a.max() <= 1.0


def test_hash_is_over_the_decoded_bytes(png_tree):
    root, items = png_tree
    arr, sha, hw = load_and_hash(root / items[0].path, 56)
    assert sha == sha256_bytes((root / items[0].path).read_bytes())
    assert hw == (56, 56)


def test_extraction_writes_store_with_receipts(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    res = extract_features(items, root, ad, tmp_path / "feat", batch_size=5, shard_rows=7, grid=2)
    assert res["failed_images"] == 0 and res["remaining"] == [] and res["shards_total"] == 4
    rd = FeatureStoreReader(tmp_path / "feat", verify=True)
    assert len(rd) == len(items) == 24
    assert rd.all("cls").shape == (24, 16) and rd.all("grid").shape == (24, 4, 16)
    m = rd.meta(5)
    assert m["image_sha256"] == sha256_bytes((root / m["path"]).read_bytes())
    assert m["camera"] is not None and m["sequence_id"].startswith("class_")
    assert all(rd.verify_row(i) for i in range(len(rd)))
    ref = rd.feature_ref(3)
    assert ref.encoder_id == ad.encoder_id and ref.feature_sha256 == rd.meta(3)["feature_sha256"]


def test_feature_values_are_batch_size_invariant(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    extract_features(items, root, ad, tmp_path / "a", batch_size=1, shard_rows=100)
    extract_features(items, root, ad, tmp_path / "b", batch_size=24, shard_rows=100)
    a, b = FeatureStoreReader(tmp_path / "a").all("cls"), FeatureStoreReader(tmp_path / "b").all("cls")
    np.testing.assert_allclose(a, b, atol=2e-3)                    # float16 storage tolerance


def test_resume_after_pause_gives_identical_store(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    extract_features(items, root, ad, tmp_path / "full", batch_size=4, shard_rows=6)
    # first run stops after 2 shards (max_shards), second run resumes
    r1 = extract_features(items, root, ad, tmp_path / "part", batch_size=4, shard_rows=6, max_shards=2)
    assert r1["remaining"] == [2, 3]
    r2 = extract_features(items, root, ad, tmp_path / "part", batch_size=4, shard_rows=6)
    assert r2["shards_written"] == 2 and r2["remaining"] == []
    full, part = FeatureStoreReader(tmp_path / "full"), FeatureStoreReader(tmp_path / "part")
    np.testing.assert_array_equal(full.all("cls"), part.all("cls"))
    assert [m["feature_sha256"] for m in full.all_metas()] == [m["feature_sha256"] for m in part.all_metas()]


def test_session_pause_stops_between_shards(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    sess = SessionManager(max_seconds=0.0, safety_margin_s=0.0)
    r = extract_features(items, root, ad, tmp_path / "p", shard_rows=6, session=sess)
    assert r["paused"] and r["shards_written"] == 0 and len(r["remaining"]) == 4


def test_rank_world_sharding_partitions_work(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    r0 = extract_features(items, root, ad, tmp_path / "w", shard_rows=6, rank=0, world=2)
    r1 = extract_features(items, root, ad, tmp_path / "w", shard_rows=6, rank=1, world=2)
    assert r0["shards_written"] == 2 and r1["shards_written"] == 2 and r1["remaining"] == []
    assert len(FeatureStoreReader(tmp_path / "w")) == 24


def test_corrupt_image_is_reported_not_dropped_silently(png_tree, tmp_path):
    root, items = png_tree
    (root / items[2].path).write_bytes(b"not an image")
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    r = extract_features(items, root, ad, tmp_path / "c", shard_rows=100)
    assert r["failed_images"] == 1
    rd = FeatureStoreReader(tmp_path / "c")
    assert len(rd) == 23
    shard_receipt = json.loads((tmp_path / "c" / "features" / "shard_000000" / "receipt.json").read_text())
    assert shard_receipt["extra"]["failed"] == [items[2].path]


def test_store_detects_bit_rot(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    extract_features(items, root, ad, tmp_path / "s", shard_rows=100)
    f = tmp_path / "s" / "features" / "shard_000000" / "cls.npy"
    b = bytearray(f.read_bytes())
    b[-1] ^= 0xFF
    f.write_bytes(bytes(b))
    with pytest.raises(IntegrityError):
        FeatureStoreReader(tmp_path / "s", verify=True)


def test_store_refuses_mixed_encoders_or_layouts(png_tree, tmp_path):
    root, items = png_tree
    extract_features(items, root, RandomProjectionAdapter(dim=16, image_size=56), tmp_path / "m", shard_rows=100)
    with pytest.raises(IntegrityError):
        extract_features(items, root, RandomProjectionAdapter(dim=16, image_size=56, seed=1), tmp_path / "m")
    with pytest.raises(IntegrityError):
        extract_features(items, root, RandomProjectionAdapter(dim=16, image_size=56), tmp_path / "m", grid=2)


def test_uncommitted_shard_without_receipt_is_ignored(png_tree, tmp_path):
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    extract_features(items, root, ad, tmp_path / "u", shard_rows=6, max_shards=1)
    (tmp_path / "u" / "features" / "shard_000001").mkdir()           # crash residue
    (tmp_path / "u" / "features" / "shard_000001" / "cls.npy").write_bytes(b"junk")
    r = extract_features(items, root, ad, tmp_path / "u", shard_rows=6)
    assert r["remaining"] == [] and len(FeatureStoreReader(tmp_path / "u", verify=True)) == 24


@pytest.mark.slow
def test_timm_dinov2_architecture_runs_random_init():
    """Architecture/plumbing check ONLY (random weights). Uses the real timm DINOv2 class, tiny config."""
    pytest.importorskip("timm")
    from rhan.encoders.adapters import TimmDinoV2Adapter
    cfg = EncoderConfig(random_init=True, image_size=56, intermediate_layers=(1,),
                        timm_kwargs=(("embed_dim", 64), ("depth", 2), ("num_heads", 2)))
    try:
        ad = TimmDinoV2Adapter(cfg)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"timm adapter could not be built offline: {e}")
    cls, patches, inter = ad.tokens(torch.randn(2, 3, 56, 56))
    assert cls.shape[0] == 2 and patches.shape[1] == 16 and len(inter) == 1


# ------------------------------------------------------------------------------------------------------------------ D-036 view degradation
def test_degradation_is_deterministic_per_image_and_independent_of_batching(png_tree, tmp_path):
    from rhan.encoders.degrade import DegradationSpec
    root, items = png_tree
    ad = RandomProjectionAdapter(dim=16, image_size=56)
    spec = DegradationSpec(("occlusion", "blur", "lowres"), 1.0, seed=3)
    extract_features(items, root, ad, tmp_path / "a", batch_size=1, shard_rows=100, degrade=spec)
    extract_features(items, root, ad, tmp_path / "b", batch_size=24, shard_rows=5, degrade=spec)
    extract_features(items, root, ad, tmp_path / "clean", batch_size=24, shard_rows=100)
    a, b, c = (FeatureStoreReader(tmp_path / n).all("cls") for n in ("a", "b", "clean"))
    np.testing.assert_allclose(a, b, atol=2e-3)
    assert np.abs(a - c).mean() > 1e-3                      # degraded features really differ from clean ones
    assert FeatureStoreReader(tmp_path / "a").meta(0)["image_sha256"] == FeatureStoreReader(tmp_path / "clean").meta(0)["image_sha256"]   # ids stay those of the original files


def test_degradation_identity_and_validation():
    import pytest as _pt
    from rhan.encoders.degrade import DegradationSpec
    assert DegradationSpec().identity() == "" and not DegradationSpec().active
    a, b = DegradationSpec(("blur",), 1.0), DegradationSpec(("blur",), 0.5)
    assert a.identity() != b.identity() and a.identity().startswith("deg-")
    with _pt.raises(ValueError):
        DegradationSpec(("smudge",)).validate()
    with _pt.raises(ValueError):
        DegradationSpec(("occlusion",), 1.0, (0.7, 0.4)).validate()


def test_occluded_fraction_follows_the_stated_range():
    from rhan.encoders.degrade import DegradationSpec, degrade_chw
    x = np.random.default_rng(0).random((3, 112, 112)).astype(np.float32)
    s = DegradationSpec(("occlusion",), 1.0, (0.3, 0.6))
    fr = [float((degrade_chw(x, f"{i:016x}" + "0" * 48, s) != x).any(0).mean()) for i in range(100)]
    assert 0.25 <= min(fr) and max(fr) <= 0.65
