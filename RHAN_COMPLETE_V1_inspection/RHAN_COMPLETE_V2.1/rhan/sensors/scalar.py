"""Scalar / time-series sensor adapter: window -> summary features.

Produces ``SensorObservation`` (quality + certificate-derived noise).  It does NOT produce
class evidence; a consumer converts observations to evidence only through an existing,
reviewed path (see INTEGRATION_WP09.md).  Out-of-range values lower ``quality``; non-finite
values raise ``CertificateError``.  Real sensor data is NOT exercised in CI.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .certificate import CertificateError, SensorCertificate, _parse_time, normalise_unit
from rhan.core.types import SensorObservation

__all__ = ["ScalarSensorAdapter", "SensorObservation", "SCALAR_MODALITIES"]


SCALAR_MODALITIES = {"temperature", "vibration", "pressure", "current", "other", "scalar", "humidity"}


class ScalarSensorAdapter:
    """Scalar/time-series window -> SensorObservation summary features."""

    def __init__(self, *, modality: str = "temperature", unit: str = "celsius"):
        self.modality = modality
        self.unit = unit

    def _validate_cert(self, cert: SensorCertificate, at: Any) -> float:
        if not isinstance(cert, SensorCertificate):
            raise CertificateError("certificate must be a SensorCertificate")
        t = _parse_time(at)
        if not cert.is_valid(at):
            raise CertificateError("sensor certificate is not valid at the evaluation time")
        # One rule for both adapters: certificate modality and unit must match the adapter.
        if cert.modality != self.modality:
            raise CertificateError(f"wrong modality: expected {self.modality!r}, got {cert.modality!r}")
        if normalise_unit(cert.unit) != normalise_unit(self.unit):
            raise CertificateError(f"wrong unit: expected {self.unit!r}, got {cert.unit!r}")
        return t

    @staticmethod
    def _features(values: np.ndarray) -> Dict[str, float]:
        v = np.asarray(values, dtype=float).reshape(-1)
        if v.size == 0:
            raise CertificateError("scalar window must be non-empty")
        if not np.isfinite(v).all():
            raise CertificateError("scalar window contains non-finite values")
        mean = float(np.mean(v))
        std = float(np.std(v, ddof=0))
        if v.size >= 2:
            x = np.arange(v.size, dtype=float)
            xm = x - x.mean()
            denom = float((xm * xm).sum())
            slope = float((xm * (v - v.mean())).sum() / denom) if denom != 0 else 0.0
        else:
            slope = 0.0
        rng = float(v.max() - v.min())
        return {"mean": mean, "std": std, "slope": slope, "range": rng}

    def process(self, window: Any, cert: SensorCertificate, *, at: Any) -> SensorObservation:
        t = self._validate_cert(cert, at)
        arr = np.asarray(window, dtype=float).reshape(-1)
        if arr.size == 0:
            raise CertificateError("scalar window must be non-empty")
        if not np.isfinite(arr).all():
            raise CertificateError("scalar window contains non-finite values")
        feats = self._features(arr)
        oor = float(np.mean((arr < float(cert.range_min)) | (arr > float(cert.range_max))))
        quality = float(np.clip(1.0 - oor, 0.0, 1.0))
        noise = float(cert.noise_sigma)
        return SensorObservation(
            sensor_id=cert.sensor_id,
            modality=cert.modality,
            unit=cert.unit,
            mean=feats["mean"],
            std=feats["std"],
            slope=feats["slope"],
            range=feats["range"],
            out_of_range_fraction=oor,
            quality=quality,
            noise=noise,
            noise_sigma=noise,
            certificate_id=cert.certificate_id,
            at=t,
        )

    def __call__(self, window: Any, cert: SensorCertificate, *, at: Any) -> SensorObservation:
        return self.process(window, cert, at=at)
