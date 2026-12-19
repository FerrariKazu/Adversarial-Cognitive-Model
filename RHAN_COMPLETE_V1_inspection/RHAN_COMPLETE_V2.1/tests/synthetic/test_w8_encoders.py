"""WP08 tests: table-driven DINOv3 adapter (licence gate, pinned safetensors-only fetch, cache keys).

Real DINOv3 weights are not exercised in CI; a fake timm model and a local weights file stand in.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rhan.core.errors import ConfigError, IntegrityError
from rhan.encoders import (DINOV3_B16_REPO, DINOV3_B16_REVISION, DINOV3_B16_TIMM, DINOV3_TABLE, EncoderConfig,
                           FeatureStoreWriter, LicenseReviewRequired, StoreSpec, TimmDinoV3Adapter, build_encoder)
from rhan.encoders.adapters import DINOV3_MIN_TIMM


class _FakeTimm(torch.nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.embed_dim = 8
        self.patch_embed = SimpleNamespace(patch_size=(16, 16))
        self.num_prefix_tokens = 5
        self.loaded = None

    def forward_features(self, x):
        B = x.shape[0]
        return torch.ones(B, 9, 8, dtype=x.dtype)

    def load_state_dict(self, sd, strict=False):
        self.loaded = sd
        return [], []


def test_dinov3_requires_licence_acknowledgement():
    with pytest.raises(LicenseReviewRequired, match="DINOv3"):
        build_encoder("dinov3", EncoderConfig())
    with pytest.raises(LicenseReviewRequired):
        build_encoder("dinov3")


def test_dinov3_table_is_pinned_and_only_verified_rows():
    assert DINOV3_TABLE
    for name, spec in DINOV3_TABLE.items():
        assert len(spec.revision) == 40 and re.fullmatch(r"[0-9a-f]{40}", spec.revision)
        assert spec.patch_size > 0 and spec.prefix_tokens > 0
    b = DINOV3_TABLE[DINOV3_B16_TIMM]
    assert b.repo == DINOV3_B16_REPO and b.revision == DINOV3_B16_REVISION and b.patch_size == 16 and b.prefix_tokens == 5
    assert DINOV3_MIN_TIMM == "1.0.20"
    # unlisted name and mismatched revision fail closed
    timm = pytest.importorskip("timm")
    with pytest.raises(ConfigError):
        TimmDinoV3Adapter(EncoderConfig(name="vit_small_patch16_dinov3", hf_repo="x", revision="b" * 40, license_acknowledged=True))
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _FakeTimm())
    try:
        with pytest.raises(ConfigError):
            TimmDinoV3Adapter(EncoderConfig(name=DINOV3_B16_TIMM, hf_repo=DINOV3_B16_REPO, revision="b" * 40,
                                            license_acknowledged=True))
    finally:
        monkeypatch.undo()


def test_build_encoder_dinov3_with_ack_constructs_adapter_and_tokens(monkeypatch, tmp_path):
    timm = pytest.importorskip("timm")
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _FakeTimm())
    wpath = tmp_path / "model.pt"
    torch.save({"dummy": torch.zeros(1)}, wpath)
    cfg = EncoderConfig(name=DINOV3_B16_TIMM, hf_repo=DINOV3_B16_REPO, revision=DINOV3_B16_REVISION,
                        weights_file=str(wpath), image_size=32, license_acknowledged=True)
    a = build_encoder("dinov3", cfg)
    assert isinstance(a, TimmDinoV3Adapter)
    assert a.patch == 16 and a.image_size == 32 and a.dim == 8
    assert "#p16#" in a.encoder_id and DINOV3_B16_REVISION[:12] in a.encoder_id
    cls, patches, inter = a.tokens(torch.zeros(2, 3, 32, 32))
    assert cls.shape == (2, 8) and patches.shape == (2, 4, 8) and inter == []
    with pytest.raises(ConfigError):
        TimmDinoV3Adapter(EncoderConfig(name=DINOV3_B16_TIMM, hf_repo=DINOV3_B16_REPO, revision=DINOV3_B16_REVISION,
                                        weights_file=str(wpath), image_size=32, license_acknowledged=True,
                                        intermediate_layers=(0,)))


def test_dinov3_fetches_only_model_safetensors_never_pytorch_bin(monkeypatch, tmp_path):
    timm = pytest.importorskip("timm")
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _FakeTimm())
    wpath = tmp_path / "model.safetensors.pt"
    torch.save({"dummy": torch.zeros(1)}, wpath)
    calls = []
    import huggingface_hub
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, filename, revision=None, **kw: (calls.append((repo, filename, revision)) or str(wpath)))
    cfg = EncoderConfig(name=DINOV3_B16_TIMM, hf_repo=DINOV3_B16_REPO, revision=DINOV3_B16_REVISION,
                        image_size=32, license_acknowledged=True)
    TimmDinoV3Adapter(cfg)
    assert calls == [(DINOV3_B16_REPO, "model.safetensors", DINOV3_B16_REVISION)]
    assert all(f != "pytorch_model.bin" for _, f, _ in calls)


def test_cache_keys_differ_and_store_refuses_different_encoder(tmp_path):
    timm = pytest.importorskip("timm")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: _FakeTimm())
    try:
        wpath = tmp_path / "m.pt"
        torch.save({"dummy": torch.zeros(1)}, wpath)
        a = TimmDinoV3Adapter(EncoderConfig(name=DINOV3_B16_TIMM, hf_repo=DINOV3_B16_REPO, revision=DINOV3_B16_REVISION,
                                            weights_file=str(wpath), image_size=32, license_acknowledged=True))
    finally:
        monkeypatch.undo()
    assert a.encoder_id != "vit_base_patch14_dinov2.lvd142m@4685c99dabff#p14#abc"
    spec = StoreSpec(8, 0, 0)
    root = tmp_path / "store"
    FeatureStoreWriter(root, spec, "dinov2-id", "preproc", "features")
    with pytest.raises(IntegrityError):
        FeatureStoreWriter(root, spec, a.encoder_id, "preproc", "features")


def test_no_top_level_import_of_optional_encoder_packages_or_torch_hub_load():
    root = Path(__file__).resolve().parents[2] / "rhan"
    pat = re.compile(r"^\s*(?:import|from)\s+(?:anyup|dinov3|facebook)\b", re.M)
    offenders = []
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        if pat.search(txt):
            offenders.append(str(p.relative_to(root)))
        if "torch.hub.load" in txt:
            offenders.append(str(p.relative_to(root)) + " (torch.hub.load)")
    assert not offenders, offenders
