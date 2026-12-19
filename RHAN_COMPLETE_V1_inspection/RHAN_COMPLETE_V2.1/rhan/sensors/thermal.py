"""Thermal-frame adapter: a Celsius temperature map becomes an encoder input.

The adapter validates the frame against its certificate, builds a per-certificate
normalised pseudo-image, runs it through the SAME encoder path as RGB (the encoder is
passed in by the caller), and - only if a head exists for the ``thermal`` modality -
produces per-view logits.  It never reuses an RGB head silently: when no head is
registered for the modality it returns a ``NoHeadForModality`` instead of logits.

Out-of-range values lower ``quality`` (fraction of pixels inside the certificate range);
non-finite values or wrong shapes raise ``CertificateError``.  Real weights are NOT
exercised in CI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .certificate import CertificateError, SensorCertificate, _parse_time, normalise_unit

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

from rhan.core.errors import ConfigError


class NoHeadForModality(ConfigError):
    """Returned (not raised) when no head is registered for the sensor modality."""


@dataclass
class ThermalResult:
    certificate: SensorCertificate
    pseudo_image: Any = None
    features: Any = None
    logits: Any = None
    no_head: Optional[NoHeadForModality] = None
    at: Optional[float] = None
    quality: float = 1.0

    def __getitem__(self, key):
        return getattr(self, key, None) if key in self.__dataclass_fields__ else None

    def to_dict(self) -> dict:
        return {
            "certificate": self.certificate.to_dict() if hasattr(self.certificate, "to_dict") else self.certificate,
            "pseudo_image": None if self.pseudo_image is None else np.asarray(self.pseudo_image).tolist() if np.isscalar(self.pseudo_image) is False else self.pseudo_image,
            "features": None if self.features is None else (self.features.tolist() if hasattr(self.features, "tolist") else self.features),
            "logits": None if self.logits is None else (self.logits.tolist() if hasattr(self.logits, "tolist") else self.logits),
            "no_head": None if self.no_head is None else str(self.no_head),
            "at": self.at,
            "quality": float(self.quality),
        }


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ThermalFrameAdapter:
    """Temperature map (H, W) -> normalised pseudo-image -> encoder features / head logits."""

    def __init__(self, *, encoder: Any = None, head: Any = None, heads: Optional[Dict[str, Any]] = None,
                 modality: str = "thermal", unit: str = "celsius"):
        self.modality = modality
        self.unit = unit
        self.encoder = encoder
        self.heads: Dict[str, Any] = {}
        if heads is not None:
            if not isinstance(heads, dict):
                raise TypeError("heads must be a mapping of modality -> head")
            self.heads.update(heads)
        if head is not None:
            self.heads[self.modality] = head

    def _validate(self, cert: SensorCertificate, frame: Any, at: Any) -> float:
        if not isinstance(cert, SensorCertificate):
            raise CertificateError("certificate must be a SensorCertificate")
        t = _parse_time(at)
        if not cert.is_valid(at):
            raise CertificateError("sensor certificate is not valid at the evaluation time")
        if cert.modality != self.modality:
            raise CertificateError(f"wrong modality: expected {self.modality!r}, got {cert.modality!r}")
        if normalise_unit(cert.unit) != normalise_unit(self.unit):
            raise CertificateError(f"wrong unit: expected {self.unit!r}, got {cert.unit!r}")
        arr = np.asarray(frame)
        if arr.ndim != 2:
            raise CertificateError("thermal frame must be a 2-D temperature map (H, W)")
        if arr.size == 0:
            raise CertificateError("thermal frame must be non-empty")
        if not np.issubdtype(arr.dtype, np.number):
            try:
                arr = arr.astype(float)
            except Exception:
                raise CertificateError("thermal frame must be numeric")
        if not np.isfinite(arr).all():
            raise CertificateError("thermal frame contains NaN or non-finite values")
        return t

    @staticmethod
    def _quality(frame: np.ndarray, cert: SensorCertificate) -> float:
        arr = np.asarray(frame, dtype=np.float64)
        lo, hi = float(cert.range_min), float(cert.range_max)
        outside = (arr < lo) | (arr > hi)
        return float(np.clip(1.0 - float(np.mean(outside)), 0.0, 1.0))

    def _pseudo_image(self, frame: np.ndarray, cert: SensorCertificate) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float64)
        denom = float(cert.range_max) - float(cert.range_min)
        if denom <= 0:
            denom = 1.0
        norm = (arr - float(cert.range_min)) / denom
        norm = np.clip(norm, 0.0, 1.0)
        img = np.stack([norm, norm, norm], axis=-1).astype(np.float32)
        img = (img - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        return img

    def process(self, frame: Any, cert: SensorCertificate, *, at: Any) -> ThermalResult:
        t = self._validate(cert, frame, at)
        arr = np.asarray(frame, dtype=np.float64)
        quality = self._quality(arr, cert)
        pseudo = self._pseudo_image(arr, cert)
        # encoder path: EncoderAdapter.tokens(x) -> (cls (B,D), patches (B,N,D), intermediate)
        cls = None
        patches = None
        if self.encoder is not None:
            import torch
            x = torch.from_numpy(np.ascontiguousarray(pseudo.transpose(2, 0, 1))[None]).float()
            with torch.no_grad():
                out = self.encoder.tokens(x)
            cls = out[0]
            patches = out[1]
            if hasattr(cls, "detach"):
                cls = cls.detach().cpu().numpy()
            if hasattr(patches, "detach"):
                patches = patches.detach().cpu().numpy()
        head = self.heads.get(self.modality)
        if head is None:
            nh = NoHeadForModality(f"no head registered for modality {self.modality!r}")
            return ThermalResult(certificate=cert, pseudo_image=pseudo, features=cls, logits=None,
                                 no_head=nh, at=t, quality=quality)
        logits = None
        if cls is not None:
            arr_cls = np.asarray(cls)
            feat = arr_cls if arr_cls.ndim == 2 else arr_cls.reshape(1, -1)
            if hasattr(head, "logits_np"):
                logits = head.logits_np(np.asarray(feat, dtype=np.float32))
            elif hasattr(head, "forward"):
                import torch
                with torch.no_grad():
                    lo = head(torch.from_numpy(np.asarray(feat, dtype=np.float32)))
                logits = lo.detach().cpu().numpy()
            else:
                logits = np.asarray(head(feat))
        return ThermalResult(certificate=cert, pseudo_image=pseudo, features=cls, logits=logits,
                             no_head=None, at=t, quality=quality)

    def __call__(self, frame: Any, cert: SensorCertificate, *, at: Any) -> ThermalResult:
        return self.process(frame, cert, at=at)
