"""Encoder adapters (W0).

An adapter turns a normalised image batch into (cls, patch_tokens) and declares an identity string that
is embedded in every cached feature.  The default is frozen DINOv2 ViT-B/14 loaded through timm at a
PINNED hub revision; other encoders are optional adapters that refuse to load until their licence/data
overlap review is acknowledged (see LICENSE_AND_DATA_RIGHTS.md).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from ..core.config import BaseConfig
from ..core.errors import ConfigError, IntegrityError
from ..core.hashing import sha256_file

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Pinned in this bundle from the Hugging Face model API on 2026-11-22 (apache-2.0 per the model card tags):
DINOV2_B14_TIMM = "vit_base_patch14_dinov2.lvd142m"
DINOV2_B14_REPO = "timm/vit_base_patch14_dinov2.lvd142m"
DINOV2_B14_REVISION = "4685c99dabffe5affac90bd99dbffd25801ae58d"

# DINOv3 table (name, repo, verified revision, patch size, prefix tokens).  Only rows with a verified revision
# are listed: currently ViT-B/16 only.  ViT-S/16 and ViT-L/16 are added as rows when their revisions are verified;
# ConvNeXt needs a different feature adapter (stride 32, no CLS) and is a follow-up, not implemented here.
# Minimum timm version registering vit_base_patch16_dinov3: timm>=1.0.20 (DINOv3 added 2025-09-17).
DINOV3_MIN_TIMM = "1.0.20"
DINOV3_B16_TIMM = "vit_base_patch16_dinov3.lvd1689m"
DINOV3_B16_REPO = "timm/vit_base_patch16_dinov3.lvd1689m"
DINOV3_B16_REVISION = "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"


@dataclass(frozen=True)
class DinoV3Spec:
    name: str
    repo: str
    revision: str
    patch_size: int
    prefix_tokens: int


DINOV3_TABLE: Dict[str, DinoV3Spec] = {
    DINOV3_B16_TIMM: DinoV3Spec(DINOV3_B16_TIMM, DINOV3_B16_REPO, DINOV3_B16_REVISION, 16, 5),
}


def _offline_env() -> bool:
    return any(os.environ.get(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"))


class LicenseReviewRequired(ConfigError):
    pass


@dataclass(frozen=True)
class EncoderConfig(BaseConfig):
    name: str = DINOV2_B14_TIMM
    hf_repo: str = DINOV2_B14_REPO
    revision: str = DINOV2_B14_REVISION
    weights_file: str = ""                   # local .safetensors/.bin path (e.g. a Kaggle input dataset); overrides hub
    weights_sha256: str = ""                 # expected sha256 of the weights file ("" = record, do not enforce)
    image_size: int = 224
    patch_size: int = 14
    preprocess: str = "resize_squash"        # resize_squash | resize_crop (Stage-0A parity) | letterbox
    intermediate_layers: Tuple[int, ...] = ()  # 0-based block indices whose CLS to store (e.g. (5, 8))
    random_init: bool = False                # TEST ONLY: random weights (never for experiments)
    timm_kwargs: Tuple[Tuple[str, int], ...] = ()   # overrides for tiny test models
    license_acknowledged: bool = False

    def validate(self) -> None:
        if self.preprocess not in ("resize_squash", "resize_crop", "letterbox"):
            raise ConfigError("bad preprocess")


class EncoderAdapter(ABC):
    encoder_id: str
    dim: int
    patch: int
    image_size: int

    @property
    def grid_hw(self) -> int:
        return self.image_size // self.patch

    @abstractmethod
    def tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """x: normalised (B,3,H,W) -> (cls (B,D), patches (B,N,D), intermediate CLS list [(B,D)])."""

    def to(self, device) -> "EncoderAdapter":
        return self


class TimmDinoV2Adapter(EncoderAdapter):
    def __init__(self, cfg: EncoderConfig):
        import timm
        self.cfg = cfg
        kw = dict(cfg.timm_kwargs)
        self.model = timm.create_model(cfg.name, pretrained=False, num_classes=0, img_size=cfg.image_size, **kw)
        self.weights_sha256 = "random-init"
        if not cfg.random_init:
            path = self._resolve_weights()
            self.weights_sha256 = sha256_file(path)
            if cfg.weights_sha256 and cfg.weights_sha256 != self.weights_sha256:
                raise IntegrityError(f"weights sha256 mismatch: expected {cfg.weights_sha256[:12]}…, got {self.weights_sha256[:12]}…")
            self._load(path)
        self.model.eval().requires_grad_(False)
        self.dim, self.patch, self.image_size = self.model.embed_dim, self.model.patch_embed.patch_size[0], cfg.image_size
        self.encoder_id = f"{cfg.name}@{cfg.revision[:12] if not cfg.random_init else 'RANDOM'}#{self.weights_sha256[:12]}"

    def _resolve_weights(self) -> Path:
        c = self.cfg
        if c.weights_file:
            return Path(c.weights_file)
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(c.hf_repo, "model.safetensors", revision=c.revision))

    def _load(self, path: Path) -> None:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(path))
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("head.") and k != "mask_token"}
        if "pos_embed" in sd and hasattr(self.model, "pos_embed") and sd["pos_embed"].shape != self.model.pos_embed.shape:
            from timm.layers import resample_abs_pos_embed
            sd["pos_embed"] = resample_abs_pos_embed(
                sd["pos_embed"],
                new_size=self.model.patch_embed.grid_size,
                num_prefix_tokens=getattr(self.model, "num_prefix_tokens", 1),
            )
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("head")]
        if bad or unexpected:
            raise IntegrityError(f"weight/state mismatch missing={bad[:5]} unexpected={list(unexpected)[:5]}")

    def to(self, device):
        self.model.to(device)
        return self

    @torch.no_grad()
    def tokens(self, x):
        t = self.model.forward_features(x)                 # (B, P+N, D) after final norm
        npfx = getattr(self.model, "num_prefix_tokens", 1)
        cls, patches = t[:, 0], t[:, npfx:]
        inter: List[torch.Tensor] = []
        if self.cfg.intermediate_layers:
            outs = self.model.get_intermediate_layers(x, n=list(self.cfg.intermediate_layers), return_prefix_tokens=True,
                                                      norm=True)
            inter = [pfx[:, 0] for (_pt, pfx) in outs]
        return cls, patches, inter


class TimmDinoV3Adapter(EncoderAdapter):
    """Table-driven DINOv3 ViT adapter: one class, rows in ``DINOV3_TABLE`` (currently ViT-B/16 only).

    Fetches ONLY ``model.safetensors`` at the pinned revision (never ``pytorch_model.bin``).  Real weights are not
    exercised in CI.  ``license_acknowledged`` gates construction in ``build_encoder``.
    """

    def __init__(self, cfg: EncoderConfig):
        import timm
        spec = DINOV3_TABLE.get(cfg.name) or next((s for s in DINOV3_TABLE.values() if s.repo == cfg.hf_repo or s.name == cfg.name), None)
        if spec is None:
            raise ConfigError(f"unlisted DINOv3 encoder {cfg.name!r} / repo {cfg.hf_repo!r}; add a verified table row first")
        if cfg.revision != spec.revision or cfg.hf_repo != spec.repo or cfg.name != spec.name:
            raise ConfigError(f"DINOv3 must use the pinned table row {spec.name}@{spec.revision}; got {cfg.name}@{cfg.revision}")
        if cfg.intermediate_layers:
            raise ConfigError("DINOv3 (timm) has no get_intermediate_layers; intermediate_layers must be empty")
        self.cfg, self.spec = cfg, spec
        kw = dict(cfg.timm_kwargs)
        self.model = timm.create_model(cfg.name, pretrained=False, num_classes=0, img_size=cfg.image_size, **kw)
        self.weights_sha256 = "random-init"
        if not cfg.random_init:
            path = self._resolve_weights()
            self.weights_sha256 = sha256_file(path)
            if cfg.weights_sha256 and cfg.weights_sha256 != self.weights_sha256:
                raise IntegrityError(f"weights sha256 mismatch: expected {cfg.weights_sha256[:12]}…, got {self.weights_sha256[:12]}…")
            self._load(path)
        self.model.eval().requires_grad_(False)
        self.dim = self.model.embed_dim
        self.patch = int(spec.patch_size)
        self.image_size = int(cfg.image_size)
        self.prefix_tokens = int(spec.prefix_tokens)
        self.encoder_id = f"{cfg.name}@{cfg.revision[:12]}#p{self.patch}#{self.weights_sha256[:12]}"

    def _resolve_weights(self) -> Path:
        c = self.cfg
        if c.weights_file:
            return Path(c.weights_file)
        from huggingface_hub import hf_hub_download
        if _offline_env():
            from ..core.errors import DependencyUnavailable
            raise DependencyUnavailable(f"offline mode: DINOv3 weights for {c.hf_repo}@{c.revision[:12]} need a local weights_file")
        # ONLY the safetensors file is ever named; pytorch_model.bin is never fetched.
        return Path(hf_hub_download(c.hf_repo, "model.safetensors", revision=c.revision))

    def _load(self, path: Path) -> None:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(path))
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("head.") and k != "mask_token"}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("head")]
        if bad or unexpected:
            raise IntegrityError(f"weight/state mismatch missing={bad[:5]} unexpected={list(unexpected)[:5]}")

    def to(self, device):
        self.model.to(device)
        return self

    @torch.no_grad()
    def tokens(self, x):
        t = self.model.forward_features(x)
        cls, patches = t[:, 0], t[:, self.prefix_tokens:]
        return cls, patches, []


class RandomProjectionAdapter(EncoderAdapter):
    """Cheap deterministic stand-in encoder for CPU tests and smoke runs (NOT a visual model)."""

    def __init__(self, dim: int = 32, patch: int = 14, image_size: int = 56, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.proj = torch.randn(3 * patch * patch, dim, generator=g) / (3 * patch * patch) ** 0.5
        self.dim, self.patch, self.image_size = dim, patch, image_size
        self.encoder_id = f"random-projection-d{dim}-s{seed}"

    @torch.no_grad()
    def tokens(self, x):
        B, C, H, W = x.shape
        p = self.patch
        u = x.unfold(2, p, p).unfold(3, p, p)                       # B,C,h,w,p,p
        u = u.permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * p * p)
        patches = torch.tanh(u @ self.proj)
        cls = patches.mean(1)
        return cls, patches, []


_REGISTRY = {"dinov2-b14": lambda cfg: TimmDinoV2Adapter(cfg),
             "dinov3": lambda cfg: TimmDinoV3Adapter(_dinov3_cfg(cfg))}
_NEEDS_REVIEW = {
    "dinov3": "DINOv3 uses the custom, gated 'DINOv3 License'; legal review + ImageNet-overlap check required (BLOCKERS B-007)",
    "vjepa2.1": "V-JEPA 2.1 weights licence is not stated in the official README (BLOCKERS B-008)",
}


def _dinov3_cfg(cfg: Optional[EncoderConfig]) -> EncoderConfig:
    cfg = cfg or EncoderConfig()
    if cfg.name == DINOV2_B14_TIMM and cfg.hf_repo == DINOV2_B14_REPO and cfg.revision == DINOV2_B14_REVISION:
        spec = DINOV3_TABLE[DINOV3_B16_TIMM]
        return replace(cfg, name=spec.name, hf_repo=spec.repo, revision=spec.revision, patch_size=spec.patch_size)
    return cfg


def build_encoder(kind: str = "dinov2-b14", cfg: Optional[EncoderConfig] = None) -> EncoderAdapter:
    cfg = cfg or EncoderConfig()
    if kind in _NEEDS_REVIEW:
        if not cfg.license_acknowledged:
            raise LicenseReviewRequired(f"{kind}: {_NEEDS_REVIEW[kind]}")
        if kind != "dinov3":
            raise NotImplementedError(f"{kind}: adapter slot reserved; implement EncoderAdapter and register it after review")
        return TimmDinoV3Adapter(_dinov3_cfg(cfg))
    if kind not in _REGISTRY:
        raise ConfigError(f"unknown encoder kind {kind!r}")
    return _REGISTRY[kind](cfg)


def register_encoder(kind: str, factory) -> None:
    _REGISTRY[kind] = factory
