"""Owner-facing Kaggle runner: explicit local checkpoint + SHA, no downloads or checkpoint selection."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from rhan.core.errors import ConfigError


def _load_runner():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "g12_dinov2_kaggle_runner.py"
    assert path.is_file(), "the Kaggle runner script must exist"
    spec = importlib.util.spec_from_file_location("g12_dinov2_kaggle_runner", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_runner_requires_explicit_local_checkpoint_and_expected_sha(tmp_path):
    mod = _load_runner()
    p = tmp_path / "approved.safetensors"
    p.write_bytes(b"fixture bytes")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    cmd = mod.build_smoke_command(str(p), expected_sha256=digest, device="cpu", image_size=224,
                                  n_scenes=2, min_coverage=0.5, seed=7, cache_dir=None, out=str(tmp_path / "out.json"))
    assert cmd[0].endswith("python") or "python" in cmd[0].lower() or cmd[0] == mod.sys.executable
    assert str(mod.ROOT / "scripts" / "g12_dinov2_smoke.py") in cmd
    assert "--weights" in cmd and str(p) in cmd
    assert "--weights-sha256" in cmd and digest in cmd
    assert "--device" in cmd and "cpu" in cmd and "--out" in cmd
    assert "--image-size" in cmd and "224" in cmd and "--n-scenes" in cmd and "2" in cmd
    with pytest.raises(ConfigError):
        mod.build_smoke_command(str(tmp_path / "missing.safetensors"), expected_sha256=digest)
    bad = tmp_path / "model.bin"
    bad.write_bytes(b"x")
    with pytest.raises(ConfigError):
        mod.build_smoke_command(str(bad), expected_sha256=digest)
    with pytest.raises(ConfigError):
        mod.build_smoke_command(str(p), expected_sha256="")
    with pytest.raises(ConfigError):
        mod.build_smoke_command(str(p), expected_sha256="not-a-sha")


def test_runner_has_no_default_checkpoint_path_or_downloader_flag():
    mod = _load_runner()
    src = (Path(__file__).resolve().parents[2] / "scripts" / "g12_dinov2_kaggle_runner.py").read_text(encoding="utf-8")
    assert "hf_hub_download" not in src
    assert "trust_remote_code" not in src
    parser = mod.build_parser()
    actions = {a.option_strings[0]: a for a in parser._actions if a.option_strings}
    assert "--weights" in actions and "--weights-sha256" in actions
    assert actions["--weights"].required is True
    assert actions["--weights-sha256"].required is True
    assert actions["--weights"].default is None
