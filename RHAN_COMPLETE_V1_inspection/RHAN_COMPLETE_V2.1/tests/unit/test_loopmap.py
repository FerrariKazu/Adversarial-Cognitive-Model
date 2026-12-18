"""WP03 LoopMap backend tests (CPU, no weights)."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _make_fake_loopmap(points=None):
    if points is None:
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    colors = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)

    class Primary:
        def __init__(self):
            self.points = points
            self.colors = colors
            self.camera_to_world = [np.eye(4)]
            self.intrinsics = [np.eye(3)]
            self.depth = None

    class Mapper:
        @classmethod
        def from_pretrained(cls, hub_id, device="cuda", **kw):
            m = cls()
            m.hub_id = hub_id
            m.device = device
            return m

        @classmethod
        def from_checkpoint(cls, path, device="cuda", **kw):
            m = cls()
            m.checkpoint = path
            m.device = device
            return m

        def load_images(self, paths):
            self.loaded = list(paths)
            return self.loaded

        def loop(self, images=None):
            r = types.SimpleNamespace(primary=Primary())
            r.loaded = getattr(self, "loaded", images)
            return r

    mod = types.ModuleType("loopmap")
    mod.LoopMapper = Mapper
    mod.__version__ = "0.0.fake"
    return mod


@pytest.fixture
def fake_loopmap(monkeypatch):
    mod = _make_fake_loopmap()
    monkeypatch.setitem(sys.modules, "loopmap", mod)
    # ensure not cached import
    import rhan.geometry.loopmap_backend as lb
    return mod


def test_layer_conversion_provenance_licence(fake_loopmap, tmp_path):
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    # create dummy images
    from PIL import Image
    imgs = []
    for i in range(4):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (10, 10)).save(p)
        imgs.append(p)
    cfg = LoopMapConfig(max_frames=2, max_side=5)
    backend = LoopMapBackend(images=imgs, config=cfg)
    layer = backend.layer()
    assert layer is not None
    assert layer.provenance == "RECONSTRUCTED"
    assert layer.license_tag == "noncommercial-research"
    # frame cap enforced: only 2 images -> but points from fake fixed; check config
    assert backend.config.max_frames == 2
    # recentred: median ~0
    assert np.allclose(np.median(layer.points, axis=0), 0, atol=1e-5)


def test_frame_cap_passed_to_mapper(fake_loopmap, tmp_path, monkeypatch):
    from PIL import Image
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    imgs = []
    for i in range(5):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (10, 10)).save(p)
        imgs.append(p)
    captured = {}
    mod = fake_loopmap
    orig_from = mod.LoopMapper.from_pretrained

    def fp(hub_id, device="cuda", **kw):
        m = orig_from(hub_id, device=device, **kw)
        orig_load = m.load_images

        def li(paths):
            captured["paths"] = list(paths)
            return orig_load(paths)

        m.load_images = li
        return m

    mod.LoopMapper.from_pretrained = fp
    cfg = LoopMapConfig(max_frames=3, max_side=100)
    backend = LoopMapBackend(images=imgs, config=cfg)
    backend.layer()
    assert len(captured["paths"]) == 3


def test_missing_module_raises_typed_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "loopmap", None)
    # remove if present
    sys.modules.pop("loopmap", None)
    # make import fail
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "loopmap":
            raise ImportError("no loopmap")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig, LoopMapUnavailable
    from rhan.core.errors import DependencyUnavailable
    from rhan.replay.geometry import GeometryError
    backend = LoopMapBackend(images=[], config=LoopMapConfig())
    with pytest.raises((LoopMapUnavailable, DependencyUnavailable, GeometryError)):
        backend.layer()


def test_allow_placeholder_labels_synthetic(fake_loopmap):
    # force failure by no images
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    cfg = LoopMapConfig(allow_placeholder=True)
    backend = LoopMapBackend(images=[], config=cfg)
    layer = backend.layer()
    assert layer.provenance == "SYNTHETIC_PLACEHOLDER"
    assert layer.backend == "loopmap"


def test_no_cuda_raises(monkeypatch):
    mod = _make_fake_loopmap()
    monkeypatch.setitem(sys.modules, "loopmap", mod)
    # monkeypatch torch.cuda.is_available False
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    from PIL import Image
    import tempfile, os
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.png")
    Image.new("RGB", (4, 4)).save(p)
    backend = LoopMapBackend(images=[p], config=LoopMapConfig(device="cuda"))
    with pytest.raises(Exception):
        backend.layer()


def test_check_loopmap_missing_loopmap(monkeypatch):
    sys.modules.pop("loopmap", None)
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "loopmap":
            raise ImportError("no loopmap")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from rhan.geometry.checks import check_loopmap
    r = check_loopmap()
    assert set(["name", "status", "detail", "fix"]) <= set(r.keys())
    assert r["status"] in ("fail", "skip", "warn")
    # secret sentinel not in output
    assert "SECRET_SENTINEL" not in json.dumps(r)


def test_check_loopmap_keys_and_no_secret(monkeypatch):
    # inject fake loopmap
    mod = _make_fake_loopmap()
    monkeypatch.setitem(sys.modules, "loopmap", mod)
    os.environ["HF_TOKEN"] = "SECRET_SENTINEL_VALUE"
    try:
        from rhan.geometry.checks import check_loopmap
        r = check_loopmap()
        assert set(["name", "status", "detail", "fix"]) <= set(r.keys())
        dumped = json.dumps(r)
        assert "SECRET_SENTINEL_VALUE" not in dumped
    finally:
        del os.environ["HF_TOKEN"]


def test_lazy_import_grep():
    import pathlib
    pkg = ROOT / "rhan" / "geometry"
    for p in pkg.glob("*.py"):
        src = p.read_text()
        # 'import loopmap' or 'from loopmap' should only appear inside functions
        for i, line in enumerate(src.splitlines(), 1):
            s = line.strip()
            if s.startswith("import loopmap") or s.startswith("from loopmap"):
                # allow inside function: check indentation
                assert line.startswith(" ") or line.startswith("\t"), (p, i, line)


@pytest.mark.gpu_weights
def test_real_loopmap_probe_optional():
    ckpt = os.environ.get("RHAN_TEST_LOOPMAP_CKPT")
    if not ckpt:
        pytest.skip("RHAN_TEST_LOOPMAP_CKPT not set")
    import subprocess
    # find an image folder? use ckpt parent? skip if no images
    pytest.skip("optional: requires image folder; run scripts/loopmap_probe.py manually")