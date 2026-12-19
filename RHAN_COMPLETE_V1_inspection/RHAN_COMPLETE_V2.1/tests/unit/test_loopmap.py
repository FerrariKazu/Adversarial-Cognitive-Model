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
        points = np.array([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                           [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
                          [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                           [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]], dtype=np.float32)
    # points shape (V, H, W, 3)
    V, H, W, _ = points.shape
    colors = (np.arange(V * H * W * 3, dtype=np.uint8).reshape(V, H, W, 3))

    class Primary:
        def __init__(self):
            self.points = points
            self.camera_to_world = [np.eye(4) for _ in range(V)]
            self.intrinsics = [np.eye(3) for _ in range(V)]
            self.depth = np.zeros((V, H, W), dtype=np.float32)

        def to_numpy(self):
            return self

    class Mapper:
        @classmethod
        def from_pretrained(cls, hub_id, device="cuda", accelerate="auto", memory_efficient="auto", **kw):
            m = cls()
            m.hub_id = hub_id
            m.device = device
            m.accelerate = accelerate
            m.memory_efficient = memory_efficient
            return m

        @classmethod
        def from_checkpoint(cls, path, device="cuda", accelerate="auto", memory_efficient="auto", **kw):
            m = cls()
            m.checkpoint = path
            m.device = device
            return m

        def loop(self, images, **kw):
            r = types.SimpleNamespace(primary=Primary())
            return r

    def load_image_sequence(paths):
        arr = np.zeros((len(paths), 3, 4, 4), dtype=np.float32)
        return types.SimpleNamespace(images=arr, paths=list(paths))

    mod = types.ModuleType("loopmap")
    mod.LoopMapper = Mapper
    mod.load_image_sequence = load_image_sequence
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
    cfg = LoopMapConfig(max_frames=2, max_side=5, device="cpu")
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
    orig_load = mod.load_image_sequence

    def lis(paths):
        captured["paths"] = list(paths)
        return orig_load(paths)

    mod.load_image_sequence = lis
    cfg = LoopMapConfig(max_frames=3, max_side=100, device="cpu")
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
    backend = LoopMapBackend(images=[], config=LoopMapConfig(device="cpu"))
    with pytest.raises((LoopMapUnavailable, DependencyUnavailable, GeometryError)):
        backend.layer()


def test_allow_placeholder_labels_synthetic(fake_loopmap):
    # force failure by no images
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    cfg = LoopMapConfig(allow_placeholder=True, device="cpu")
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


def test_revision_must_be_full_40_hex(fake_loopmap, tmp_path):
    from PIL import Image
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig, LoopMapError
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    for bad in ("abc123", "Z" * 40, "a" * 39, "a" * 41):
        backend = LoopMapBackend(images=[p], config=LoopMapConfig(device="cpu", revision=bad))
        with pytest.raises((LoopMapError, ValueError)):
            backend.layer()


def test_no_typeerror_retry_when_mapper_raises(fake_loopmap, tmp_path, monkeypatch):
    from PIL import Image
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig, LoopMapError
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    calls = []

    class BoomMapper:
        @classmethod
        def from_pretrained(cls, *a, **k):
            calls.append((a, k))
            raise TypeError("real construction bug")

    monkeypatch.setattr(fake_loopmap, "LoopMapper", BoomMapper)
    backend = LoopMapBackend(images=[p], config=LoopMapConfig(device="cpu"))
    with pytest.raises(LoopMapError):
        backend.layer()
    # one call, no retry with fewer arguments
    assert len(calls) == 1
    assert "accelerate" in calls[0][1] and "memory_efficient" in calls[0][1]


def test_resolved_revision_recorded_in_layer_note(fake_loopmap, tmp_path, monkeypatch):
    from PIL import Image
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    rev = "b" * 40
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"ckpt")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    layer = LoopMapBackend(images=[p], config=LoopMapConfig(device="cpu", revision=rev)).layer()
    assert rev in layer.note
    layer2 = LoopMapBackend(images=[p], config=LoopMapConfig(device="cpu")).layer()
    assert "UNPINNED" in layer2.note or "unpinned" in layer2.note.lower()


def test_checkpoint_picked_by_name_not_first_safetensors(fake_loopmap, tmp_path, monkeypatch):
    from PIL import Image
    from rhan.geometry.loopmap_backend import LoopMapBackend, LoopMapConfig, LoopMapUnavailable
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "other.safetensors").write_bytes(b"x")
    selected = {}

    class PickMapper:
        @classmethod
        def from_checkpoint(cls, path, **kw):
            selected["path"] = path
            raise LoopMapUnavailable("stop after selection")

    monkeypatch.setattr(fake_loopmap, "LoopMapper", PickMapper)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(snap), raising=False)
    backend = LoopMapBackend(images=[p], config=LoopMapConfig(device="cpu", revision="c" * 40))
    with pytest.raises(LoopMapUnavailable):
        backend.layer()
    # model.safetensors is absent: must fail before loading any other *.safetensors
    assert "path" not in selected
    (snap / "model.safetensors").write_bytes(b"x")
    with pytest.raises(LoopMapUnavailable):
        backend.layer()
    assert selected["path"].endswith("model.safetensors")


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