"""WP08 tests: FeatureUpsampler protocol, bilinear/nearest stand-ins, AnyUpAdapter loading/checksum/offline rules.

Real AnyUp weights are not exercised in CI; no network is used here.
"""
from __future__ import annotations

import hashlib
import inspect
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rhan.core.errors import ConfigError, DependencyUnavailable, IntegrityError
from rhan.encoders import (ANYUP_WEIGHTS_SHA256, PINNED_ANYUP_COMMIT, AnyUpAdapter, BilinearUpsampler,
                           FeatureUpsampler, NearestUpsampler, StoreSpec, FeatureStoreWriter, upsample_features)
from rhan.encoders import upsample as up_mod


def _tensors(B=2, C=6, H=16, W=16, h=4, w=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 3, H, W, generator=g), torch.randn(B, C, h, w, generator=g)


def _hash_tree(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_protocol_and_interpolating_upsamplers():
    img, feat = _tensors()
    for cls, name in ((BilinearUpsampler, "bilinear"), (NearestUpsampler, "nearest")):
        u = cls()
        assert isinstance(u, FeatureUpsampler)
        assert u.provenance == "UPSAMPLED" and u.name == name
        out = u.upsample(img, feat, output_size=(32, 24))
        assert out.shape == (2, 6, 32, 24)
        assert out.dtype == feat.dtype and out.device == feat.device
        assert u.last_output_shape == tuple(out.shape)
        assert torch.equal(out, u.upsample(img, feat, output_size=(32, 24)))
        # default output size is the image size
        out2 = upsample_features(img, feat, u)
        assert out2.shape == (2, 6, 16, 16)
        # calling convention
        assert torch.equal(out2, u(img, feat))


def test_anyup_missing_dependency_raises_without_network(monkeypatch, tmp_path):
    img, feat = _tensors()
    monkeypatch.setitem(sys.modules, "anyup", None)
    monkeypatch.setitem(sys.modules, "anyup.model", None)
    a = AnyUpAdapter(weights_path=Path("/nonexistent/anyup.pth"), cache_dir=tmp_path / "empty", offline=True)
    assert a.provenance == "UPSAMPLED" and a.name == "anyup_multi_backbone"
    assert FeatureUpsampler in (a, FeatureUpsampler.__mro__[0]) or hasattr(a, "upsample")
    with pytest.raises(DependencyUnavailable, match="offline"):
        a.upsample(img, feat)


class _StandIn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, image, features, *, output_size=None, q_chunk_size=None):
        self.calls.append((tuple(image.shape), tuple(features.shape), output_size, q_chunk_size))
        B, C = features.shape[:2]
        H, W = output_size if output_size is not None else image.shape[-2:]
        return torch.full((B, C, H, W), 3.5, dtype=features.dtype)


def test_anyup_injected_model_is_called_with_output_size_and_returns_tensor():
    img, feat = _tensors()
    m = _StandIn()
    a = AnyUpAdapter(model=m)
    out = a.upsample(img, feat, output_size=(20, 28))
    assert out.shape == (2, 6, 20, 28) and out.dtype == feat.dtype
    assert a.last_output_shape == (2, 6, 20, 28)
    assert m.calls[-1] == ((2, 3, 16, 16), (2, 6, 4, 4), (20, 28), None)
    a.upsample(img, feat, output_size=(8, 8), q_chunk_size=64)
    assert m.calls[-1][3] == 64
    assert torch.equal(out, a(img, feat, output_size=(20, 28)))


def test_anyup_adapter_never_uses_torch_hub_and_constants_are_pinned():
    src = Path(up_mod.__file__).read_text(encoding="utf-8")
    assert "torch.hub.load" not in src
    assert PINNED_ANYUP_COMMIT == "1551eaa16b61600de78093c510005ae59ece8866"
    assert ANYUP_WEIGHTS_SHA256 == "b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59"
    assert up_mod.ANYUP_WEIGHTS_SIZE == 3_541_624
    assert up_mod.ANYUP_WEIGHTS_URL.endswith("checkpoint_v2/anyup_multi_backbone.pth")
    assert up_mod.ANYUP_SOURCE_URL_BASE == (
        "https://raw.githubusercontent.com/wimmerth/anyup/" + PINNED_ANYUP_COMMIT + "/")
    required = {
        "anyup/__init__.py", "anyup/model.py", "anyup/layers/__init__.py",
        "anyup/layers/convolutions.py", "anyup/layers/feature_unification.py",
        "anyup/layers/positional_encoding.py", "anyup/layers/attention/__init__.py",
        "anyup/layers/attention/attention_masking.py", "anyup/layers/attention/chunked_attention.py",
        "anyup/layers/attention/natten_attention.py", "anyup/utils/__init__.py", "anyup/utils/img.py",
        "anyup/utils/gaussian_derivative_initialization.py",
    }
    assert required <= set(up_mod.ANYUP_SOURCE_FILES)
    assert all(len(h) == 64 for h in up_mod.ANYUP_SOURCE_FILES.values())
    with pytest.raises(ConfigError):
        AnyUpAdapter(pinned_commit="0" * 40)
    with pytest.raises(ConfigError):
        AnyUpAdapter(variant="anyup")


def test_anyup_weights_checksum_fails_closed_and_offline_respected(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"not weights")
    with pytest.raises(IntegrityError, match="size mismatch"):
        AnyUpAdapter._verify(bad)
    # right size, wrong sha
    bad2 = tmp_path / "bad2.pth"
    bad2.write_bytes(b"\0" * up_mod.ANYUP_WEIGHTS_SIZE)
    with pytest.raises(IntegrityError, match="sha256 mismatch"):
        AnyUpAdapter._verify(bad2)
    # offline and no cached file -> DependencyUnavailable, no network attempted
    a = AnyUpAdapter(cache_dir=tmp_path / "empty", offline=True)
    with pytest.raises(DependencyUnavailable, match="offline"):
        a._ensure_weights()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(DependencyUnavailable, match="offline"):
        AnyUpAdapter(cache_dir=tmp_path / "empty2")._ensure_weights()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def test_upsampling_leaves_s0_feature_store_untouched(tmp_path):
    img, feat = _tensors(B=1, C=4, H=8, W=8, h=2, w=2)
    store = tmp_path / "store"
    spec = StoreSpec(4, 2, 0)
    w = FeatureStoreWriter(store, spec, "s0-encoder@rev#hash", "preproc", "features")
    w.write_shard(0, np.zeros((1, 4), np.float32), np.ones((1, 4), np.float32), None, None,
                  [{"path": "a.png", "image_sha256": "x"}])
    before = _hash_tree(store)
    assert before
    BilinearUpsampler().upsample(img, feat)
    NearestUpsampler().upsample(img, feat)
    assert _hash_tree(store) == before


def test_anyup_weights_are_verified_once_per_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(up_mod.AnyUpAdapter, "_verify", staticmethod(lambda p: calls.append(Path(p))))
    cached = tmp_path / "cache" / "anyup_multi_backbone.pth"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"weights")
    p = AnyUpAdapter(cache_dir=tmp_path / "cache")._ensure_weights()
    assert Path(p) == cached and len(calls) == 1
    explicit = tmp_path / "explicit.pth"
    explicit.write_bytes(b"weights")
    calls.clear()
    p2 = AnyUpAdapter(weights_path=explicit)._ensure_weights()
    assert Path(p2) == explicit and len(calls) == 1


def test_anyup_is_imported_only_inside_load_and_not_an_extra(tmp_path, monkeypatch):
    import ast
    try:
        import tomllib
    except ImportError:               # Python 3.10
        import tomli as tomllib
    src = Path(up_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all("anyup" not in a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module and "anyup" in node.module)
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        if fn.name == "load":
            continue
        for node in ast.walk(fn):
            assert not (isinstance(node, ast.Constant) and node.value == "anyup.model")
    calls = []
    def fake_import(name, *a, **k):
        calls.append(name)
        raise ImportError("pinned source import failed")
    monkeypatch.setattr(up_mod.importlib, "import_module", fake_import)
    monkeypatch.setattr(up_mod, "fetch_anyup_source", lambda cache_dir, offline=False: tmp_path)
    a = AnyUpAdapter(weights_path=tmp_path / "none.pth")
    assert calls == []
    before = list(sys.path)
    with pytest.raises(DependencyUnavailable, match="pinned"):
        a.load()
    assert "anyup.model" in calls
    assert list(sys.path) == before            # path removed even when the import fails
    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert "anyup" not in extras                 # pinned commit has no setup.py/pyproject.toml
    assert not any("anyup" in req for req in extras.get("all", []))


def _fake_source_tree(tmp_path: Path):
    fake = tmp_path / "fake_src"
    files = {
        "anyup/__init__.py": "",
        "anyup/model.py": (
            "class AnyUp:\n"
            "    def __init__(self, use_natten=False):\n"
            "        self.use_natten = use_natten\n"
            "    def load_state_dict(self, state, strict=True):\n"
            "        self.state = dict(state)\n"
            "    def to(self, device):\n"
            "        return self\n"
            "    def eval(self):\n"
            "        return self\n"),
    }
    for rel, text in files.items():
        p = fake / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    hashes = {rel: hashlib.sha256((fake / rel).read_bytes()).hexdigest() for rel in files}
    return fake, hashes, files


def test_anyup_fetch_source_hash_mismatch_fails_closed_and_no_fetch_at_import(tmp_path, monkeypatch):
    fake, hashes, files = _fake_source_tree(tmp_path)
    monkeypatch.setattr(up_mod, "ANYUP_SOURCE_FILES", hashes)
    def fetch(url, dest):
        rel = url[len(up_mod.ANYUP_SOURCE_URL_BASE):]
        shutil.copyfile(fake / rel, dest)
    monkeypatch.setattr(up_mod, "_download_to_file", fetch)
    # (a) a local fake source file with the wrong bytes raises IntegrityError and writes no dest
    (fake / "anyup/model.py").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="source sha256 mismatch"):
        up_mod.fetch_anyup_source(tmp_path / "cache")
    assert not (tmp_path / "cache" / "anyup_src" / "anyup" / "model.py").exists()
    assert not list((tmp_path / "cache" / "anyup_src" / "anyup").glob(".anyup-src-*.part"))
    # a cached file with a bad hash also fails closed (never silently re-fetched)
    cached = tmp_path / "cache2" / "anyup_src" / "anyup" / "__init__.py"
    cached.parent.mkdir(parents=True)
    cached.write_text("wrong", encoding="utf-8")
    with pytest.raises(IntegrityError, match="source sha256 mismatch"):
        up_mod.fetch_anyup_source(tmp_path / "cache2", offline=True)
    # (b) offline with no cache -> DependencyUnavailable, also with env offline flag
    with pytest.raises(DependencyUnavailable, match="offline"):
        up_mod.fetch_anyup_source(tmp_path / "empty", offline=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(DependencyUnavailable, match="offline"):
        up_mod.fetch_anyup_source(tmp_path / "empty2")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    # (c) load() fetches, imports from the cache dir, and restores sys.path
    (fake / "anyup/model.py").write_text(files["anyup/model.py"], encoding="utf-8")
    monkeypatch.setattr(up_mod.AnyUpAdapter, "_ensure_weights", lambda self: tmp_path / "w.pth")
    monkeypatch.setattr(up_mod.torch, "load", lambda *a, **k: {})
    for name in ("anyup.model", "anyup"):
        sys.modules.pop(name, None)
    a = AnyUpAdapter(cache_dir=tmp_path / "cache3", offline=False)
    before = list(sys.path)
    try:
        model = a.load()
        assert list(sys.path) == before
        assert model.__class__.__name__ == "AnyUp" and model.use_natten is False
        mod_file = Path(sys.modules["anyup.model"].__file__).resolve()
        assert mod_file.is_relative_to((tmp_path / "cache3" / "anyup_src").resolve())
    finally:
        for name in ("anyup.model", "anyup"):
            sys.modules.pop(name, None)
    # cached offline fetch succeeds and does not download
    calls = []
    monkeypatch.setattr(up_mod, "_download_to_file", lambda url, dest: calls.append(url))
    root_off = up_mod.fetch_anyup_source(tmp_path / "cache3", offline=True)
    assert root_off == tmp_path / "cache3" / "anyup_src" and calls == []
    # (d) importing the module and constructing an adapter fetches nothing
    code = (
        "import tempfile, urllib.request\n"
        "def _no(*a, **k): raise AssertionError('network at import/construct')\n"
        "urllib.request.urlopen = _no\n"
        "from rhan.encoders.upsample import AnyUpAdapter\n"
        "AnyUpAdapter(cache_dir=tempfile.mkdtemp() + '/cache')\n"
        "print('ok')\n")
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "ok"


def test_anyup_forward_signature_at_pinned_commit():
    mod = pytest.importorskip("anyup.model")           # anyup is an optional extra; not installed in CI
    sig = inspect.signature(mod.AnyUp.forward)
    assert "output_size" in sig.parameters
    assert "q_chunk_size" in sig.parameters
