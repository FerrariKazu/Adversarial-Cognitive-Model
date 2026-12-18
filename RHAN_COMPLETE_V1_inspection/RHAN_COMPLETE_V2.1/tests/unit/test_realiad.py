"""WP01 - Real-IAD dataset adapter tests (CPU, no network, no image decoding)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from rhan.core.errors import DataAuditError, LeakageError, DependencyUnavailable
from rhan.datasets.realiad import (
    RealIADIndex,
    RealIADEntry,
    RealIADError,
    SAMPLE_KEY_RE,
    iter_category_batches,
)
from rhan.datasets.realiad_fixture import make_fake_realiad
from rhan.storage.base import UploadPolicy


def test_fixture_parses_and_groups(tmp_path):
    root = make_fake_realiad(tmp_path, categories=3, samples=4, views=3)
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    assert len(idx.categories()) == 3
    # total entries: 3 cats * 4 samples * 3 views (train+test mix)
    assert len(idx.entries) > 0
    cat = idx.categories()[0]
    samples = idx.samples(cat)
    assert isinstance(samples, dict)
    assert len(samples) > 0
    sk = next(iter(samples))
    views = samples[sk]
    assert all(isinstance(v, RealIADEntry) for v in views)
    assert all(v.category == cat for v in views)
    # camera ids present
    cams = {v.camera for v in views}
    assert any(c.startswith("C") for c in cams)
    # OK entries have no mask
    ok_entries = [e for e in idx.entries if e.status == "OK"]
    assert all(e.mask_path is None for e in ok_entries)
    ng_entries = [e for e in idx.entries if e.status == "NG"]
    assert all(e.mask_path is not None for e in ng_entries)
    # masks exist on disk
    for e in ng_entries:
        assert (root / "realiad_1024" / e.mask_path).exists()


def test_sample_key_regex_matches_adeval_on_filenames():
    names = [
        "audiojack_0001_OK_C1_20230901101234.jpg",
        "audiojack_0002_OK_C2_20230901101234.jpg",
        "audiojack_0102_NG_HS_C1_20230902091544.jpg",
        "audiojack_0102_NG_HS_C2_20230902091544.jpg",
        "bottle_cap_0050_OK_C3_20230901110512.jpg",
        "bottle_cap_0102_NG_SCRATCH_C1_20230902091544.jpg",
        "usb_0001_OK_C1_20230901101234.jpg",
        "usb_0010_NG_OPEN_C4_20230902091544.jpg",
    ]
    # build 20 by repeating with different defect codes
    defects = ["HS", "SCRATCH", "OPEN", "BENT"]
    extra = []
    for i in range(12):
        extra.append(f"widget_{i:04d}_NG_{defects[i % 4]}_C{i % 4 + 1}_20230902091544.jpg")
    all_names = names + extra
    assert len(all_names) >= 20
    for nm in all_names[:20]:
        m = SAMPLE_KEY_RE.search(nm)
        assert m is not None, nm
    # sample keys end with uppercase
    for nm in all_names[:20]:
        m = SAMPLE_KEY_RE.search(nm)
        assert m.group(1)[-1].isupper()


def test_view_paths(tmp_path):
    root = make_fake_realiad(tmp_path, categories=2, samples=3, views=2)
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    sk = list(idx.samples(idx.categories()[0]).keys())[0]
    paths = idx.view_paths(sk)
    assert isinstance(paths, list)
    assert len(paths) >= 1
    assert all(isinstance(p, str) for p in paths)


def test_normal_only_violation_raises(tmp_path):
    root = make_fake_realiad(tmp_path, categories=2, samples=3, views=2, inject_leakage=True)
    with pytest.raises(LeakageError):
        RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")


def test_missing_image_raises_naming_path(tmp_path):
    root = make_fake_realiad(tmp_path, categories=1, samples=2, views=2)
    # delete an image
    idx_dummy = None
    # find a json and corrupt a path by editing
    import json
    jf = sorted((root / "realiad_jsons").glob("*.json"))[0]
    data = json.loads(jf.read_text())
    data["test"][0]["image_path"] = "nope/missing.jpg"
    jf.write_text(json.dumps(data))
    with pytest.raises(RealIADError) as ei:
        RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    assert "missing" in str(ei.value).lower() or "nope" in str(ei.value)


def test_unknown_resolution_raises(tmp_path):
    root = make_fake_realiad(tmp_path, categories=1, samples=2, views=2)
    with pytest.raises(RealIADError):
        RealIADIndex.from_json_dir(root, "realiad_9999", "realiad_jsons")


def test_windows_paths_normalised(tmp_path):
    import json
    root = make_fake_realiad(tmp_path, categories=1, samples=2, views=2)
    jf = sorted((root / "realiad_jsons").glob("*.json"))[0]
    data = json.loads(jf.read_text())
    # inject backslash path
    orig = data["test"][0]["image_path"]
    data["test"][0]["image_path"] = orig.replace("/", "\\")
    jf.write_text(json.dumps(data))
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    e = [x for x in idx.entries if x.path == orig][0] if any(x.path == orig for x in idx.entries) else None
    # at least no backslashes in stored paths
    assert all("\\" not in en.path for en in idx.entries)


def test_determinism(tmp_path):
    root = make_fake_realiad(tmp_path, categories=2, samples=3, views=2)
    a = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    b = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    assert [e.path for e in a.entries] == [e.path for e in b.entries]


def test_no_image_decoding_at_construction(monkeypatch, tmp_path):
    # monkeypatch PIL import to fail
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("blocked")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    root = make_fake_realiad(tmp_path, categories=1, samples=2, views=2)
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    assert len(idx.entries) > 0


def test_resume_from_skips_batches(tmp_path):
    root = make_fake_realiad(tmp_path, categories=1, samples=4, views=2)
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")
    cat = idx.categories()[0]
    full = list(iter_category_batches(idx, cat, 2))
    flat_full = [e.path for b in full for e in b]
    resumed = list(iter_category_batches(idx, cat, 2, resume_from=1))
    flat_resumed = [e.path for b in resumed for e in b]
    assert flat_resumed == flat_full[2:]
    # one fewer batch
    assert len(resumed) == len(full) - 1


def test_fuiad_noisy_not_rejected(tmp_path):
    root = make_fake_realiad(tmp_path, categories=1, samples=3, views=2)
    # fuiad 0.1 should parse even though train contains NG
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons_fuiad_0.1")
    assert any(e.status == "NG" for e in idx.entries if e.split == "train")


def test_sv_normal_only(tmp_path):
    root = make_fake_realiad(tmp_path, categories=1, samples=3, views=2)
    idx = RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons_sv")
    assert all(e.status == "OK" for e in idx.entries if e.split == "train")


def test_split_integrity_leak_raises(tmp_path):
    import json
    root = make_fake_realiad(tmp_path, categories=1, samples=4, views=2)
    jf = sorted((root / "realiad_jsons").glob("*.json"))[0]
    data = json.loads(jf.read_text())
    ok_test = next((e for e in data.get("test", []) if e.get("anomaly_class") == "OK"), None)
    if ok_test is not None:
        data["train"].append(dict(ok_test))
    jf.write_text(json.dumps(data))
    with pytest.raises(RealIADError):
        RealIADIndex.from_json_dir(root, "realiad_1024", "realiad_jsons")


def test_upload_policy_refuses_unreviewed(tmp_path):
    pol = UploadPolicy.default()
    with pytest.raises(Exception):
        pol.check("feature_cache", ["realiad"])


def test_adeval_wrapper_raises_when_missing():
    from rhan.datasets.realiad_eval import evaluate_with_adeval
    with pytest.raises(DependencyUnavailable):
        evaluate_with_adeval("/tmp/nope.pkl")