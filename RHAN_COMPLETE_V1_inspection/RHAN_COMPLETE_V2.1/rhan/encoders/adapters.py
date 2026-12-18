"""Encoder adapters (W0).

An adapter turns a normalised image batch into (cls, patch_tokens) and declares an identity string that
is embedded in every cached feature.  The default is frozen DINOv2 ViT-B/14 loaded through timm at a
PINNED hub revision; other encoders are optional adapters that refuse to load until their licence/data
overlap review is acknowledged (see LICENSE_AND_DATA_RIGHTS.md).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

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


_REGISTRY = {"dinov2-b14": lambda cfg: TimmDinoV2Adapter(cfg)}
_NEEDS_REVIEW = {
    "dinov3": "DINOv3 uses the custom, gated 'DINOv3 License'; legal review + ImageNet-overlap check required (BLOCKERS B-007)",
    "vjepa2.1": "V-JEPA 2.1 weights licence is not stated in the official README (BLOCKERS B-008)",
}


def build_encoder(kind: str = "dinov2-b14", cfg: Optional[EncoderConfig] = None) -> EncoderAdapter:
    cfg = cfg or EncoderConfig()
    if kind in _NEEDS_REVIEW and not cfg.license_acknowledged:
        raise LicenseReviewRequired(f"{kind}: {_NEEDS_REVIEW[kind]}")
    if kind in _NEEDS_REVIEW:
        raise NotImplementedError(f"{kind}: adapter slot reserved; implement EncoderAdapter and register it after review")
    if kind not in _REGISTRY:
        raise ConfigError(f"unknown encoder kind {kind!r}")
    return _REGISTRY[kind](cfg)


def register_encoder(kind: str, factory) -> None:
    _REGISTRY[kind] = factory
