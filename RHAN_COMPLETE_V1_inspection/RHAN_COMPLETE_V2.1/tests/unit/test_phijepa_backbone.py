import pytest

from rhan.compositional.phijepa_backbone import FrozenPhiJepaBackbone
from rhan.core.errors import ConfigError


def test_needs_a_local_file_and_its_hash():
    with pytest.raises(ConfigError):
        FrozenPhiJepaBackbone(weights_file="x.pth", weights_sha256="")
    with pytest.raises(ConfigError):
        FrozenPhiJepaBackbone(weights_file="x.safetensors", weights_sha256="0" * 64)


def test_refuses_an_unpinned_checkout(tmp_path):
    backbone = FrozenPhiJepaBackbone(weights_file="x.pth", weights_sha256="0" * 64, code_dir=tmp_path)
    with pytest.raises(ConfigError):
        backbone._load()
