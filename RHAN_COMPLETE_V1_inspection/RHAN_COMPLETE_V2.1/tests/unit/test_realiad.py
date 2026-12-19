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


def test_sample_key_regex_real_realiad_names():
    # Three fixture file names of the real Real-IAD naming scheme.
    from rhan.datasets.realiad_eval import DEFAULT_SAMPLE_KEY_PATTERN
    import re as _re

    pat = _re.compile(DEFAULT_SAMPLE_KEY_PATTERN)
    cases = {
        "audiojack/OK/S0001/audiojack_0001_OK_C1_20230901101234.jpg": "audiojack_0001_OK",
        "audiojack/NG/HS/S0102/audiojack_0102_NG_HS_C2_20230902091544.jpg": "audiojack_0102_NG_HS",
        "bottle_cap/OK/S0050/bottle_cap_0050_OK_C3_20230901110512.jpg": "bottle_cap_0050_OK",
    }
    for name, expected in cases.items():
        m = pat.search(name)
        assert m is not None, name
        assert m.group(1) == expected, (name, m.group(1))


def test_sample_key_regex_matches_adeval_on_filenames():
    import pytest
    from rhan.datasets.realiad_eval import DEFAULT_SAMPLE_KEY_PATTERN

    # When adeval is importable, the regex must equal the one the Real-IAD docs give.
    try:
        import adeval  # noqa: F401
        _adeval_available = True
    except Exception:
        _adeval_available = False
    if _adeval_available:
        assert DEFAULT_SAMPLE_KEY_PATTERN == r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_"

    names = [
        "audiojack_0001_OK_C1_20230901101234.jpg",
        "audiojack_0002_OK_C2_20230901101234.jpg",
        "audiojack_0102_NG_HS_C1_20230902091544.jpg",
        "audiojack_0102_NG_HS_C2_20230902091544.jpg",
        "bottle_cap_0050_OK_C3_20230901110512.jpg",
        "bottle_cap_0102_NG_SCRATCH_C1_20230902091544.jpg",
        "usb_0001_OK_C1_20230901101234.jpg",
        "usb_0010_NG_OPEN_C4_20230902091544.jpg",
        "widget_0001_NG_NG_BENT_WIRE_C1_20230902091544.jpg",
        "widget_0002_NG_NG_BENT_WIRE_C2_20230902091544.jpg",
        "widget_0003_NG_HS_C3_20230902091544.jpg",
        "widget_0004_NG_SCRATCH_C4_20230902091544.jpg",
        "widget_0005_NG_OPEN_C1_20230902091544.jpg",
        "widget_0006_NG_BENT_C2_20230902091544.jpg",
        "widget_0007_OK_C3_20230902091544.jpg",
        "widget_0008_OK_C4_20230902091544.jpg",
        "widget_0009_NG_HS_C1_20230902091544.jpg",
        "widget_0010_NG_OPEN_C2_20230902091544.jpg",
        "widget_0011_NG_SCRATCH_C3_20230902091544.jpg",
        "widget_0012_NG_BENT_C4_20230902091544.jpg",
    ]
    for nm in names:
        m = SAMPLE_KEY_RE.search(nm)
        assert m is not None, nm
    # defect codes with underscores parse to expected key
    m = SAMPLE_KEY_RE.search("widget_0001_NG_NG_BENT_WIRE_C1_20230902091544.jpg")
    assert m is not None
    assert m.group(1).endswith("NG_BENT_WIRE")

    # three names that must NOT match
    for bad in ["plain.jpg", "no_underscore.jpg", "1234_OK_C1.jpg"]:
        assert SAMPLE_KEY_RE.search(bad) is None, bad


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
    assert "nope/missing.jpg" in str(ei.value)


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
    from pathlib import PureWindowsPath
    # PureWindowsPath round-trip
    assert PureWindowsPath(orig.replace("/", "\\")).as_posix() == orig
    # stored path equals the POSIX original
    assert any(en.path == orig for en in idx.entries)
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


def test_write_adeval_pickle_rejects_missing_or_nonfinite_score(tmp_path):
    from rhan.datasets.realiad_eval import write_adeval_pickle
    import json as _json
    import numpy as np

    for name, rec in [
        ("missing", {"image_path": "a.jpg", "anomap": [0.0]}),
        ("none", {"image_path": "a.jpg", "anomap": [0.0], "score": None}),
        ("nan", {"image_path": "a.jpg", "anomap": [0.0], "score": float("nan")}),
        ("inf", {"image_path": "a.jpg", "anomap": [0.0], "score": float("inf")}),
    ]:
        sf = tmp_path / f"{name}.json"
        # allow_nan so the JSON file itself can carry NaN/Infinity
        sf.write_text(_json.dumps([rec], allow_nan=True), encoding="utf-8")
        with pytest.raises(RealIADError):
            write_adeval_pickle(sf, tmp_path / f"{name}.pkl")
    good = tmp_path / "good.json"
    good.write_text(_json.dumps([{"image_path": "a.jpg", "anomap": [0.0], "score": 0.5}]), encoding="utf-8")
    p = write_adeval_pickle(good, tmp_path / "good.pkl")
    assert p.exists()

def test_fuiad_normal_only_by_rate(tmp_path):
    import json
    root = make_fake_realiad(tmp_path, categories=1, samples=3, views=2)
    # 0.0 is normal-only: inject an NG entry into train -> raises
    jf = sorted((root / "realiad_jsons_fuiad_0.0").glob("*.json"))[0]
    data = json.loads(jf.read_text())
    ng_entry = dict(data["test"][0]) if data["test"] else None
    # find an NG entry in test to move
    ng_candidates = [e for e in data["test"] if e.get("anomaly_class") != "OK"]
    assert ng_candidates
    data["train"] = list(data["train"]) + [dict(ng_candidates[0])]
    jf.write_text(json.dumps(data))
    with pytest.raises(RealIADError):
        RealIADIndex.from_json_dir(root, "realiad_1024", "0.0")
    # 0.1 / 0.2 / 0.4 are not normal-only (NG in train allowed)
    for rate in ("0.1", "0.2", "0.4"):
        idx = RealIADIndex.from_json_dir(root, "realiad_1024", rate)
        assert any(e.status == "NG" for e in idx.entries if e.split == "train")


def test_adeval_wrapper_cli_argv(tmp_path, monkeypatch):
    import sys
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    # stub adeval package that is importable
    (stub_dir / "adeval").mkdir()
    (stub_dir / "adeval" / "__init__.py").write_text("")
    (stub_dir / "adeval" / "__main__.py").write_text(
        "import sys; print('ran'); sys.exit(0)\n"
    )
    monkeypatch.syspath_prepend(str(stub_dir))
    # The child process needs the stub on its path; this test needs the env override.
    monkeypatch.setenv("PYTHONPATH", str(stub_dir))
    # make the stub's __main__ capture argv to a file
    argv_file = tmp_path / "argv.txt"
    (stub_dir / "adeval" / "__main__.py").write_text(
        "import sys, json\n"
        "open(%r, 'w').write(repr(sys.argv))\n" % str(argv_file)
    )
    from rhan.datasets.realiad_eval import evaluate_with_adeval
    pkl = tmp_path / "r.pkl"
    pkl.write_bytes(b"")
    out = evaluate_with_adeval(str(pkl), sample_key_pattern="PAT", expected_views=3)
    assert argv_file.exists()
    argv = eval(argv_file.read_text())
    assert "-m" not in argv  # sys.argv of child does not include -m
    assert str(pkl) in argv
    assert "--sample_key_pat" in argv
    assert "PAT" in argv
    assert "--expected_views_per_sample" in argv
    assert "3" in argv
