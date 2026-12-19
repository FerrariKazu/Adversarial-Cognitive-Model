"""Synthetic fixtures for WP09: certificates, thermal frames, scalar windows."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .certificate import SensorCertificate
from .thermal import ThermalFrameAdapter


def _cert(at: float = 0.0, **overrides) -> SensorCertificate:
    base = dict(
        sensor_id="sensor-1",
        modality="thermal",
        unit="celsius",
        calibration_date=at - 10.0,
        valid_until=at + 10.0,
        noise_sigma=0.5,
        issuer="test-issuer",
        calibration_file_sha256="0" * 64,
        range_min=-10.0,
        range_max=50.0,
    )
    base.update(overrides)
    return SensorCertificate(**base)


def valid_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, **kw)


def expired_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, valid_until=at - 1.0, **kw)


def not_yet_valid_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, calibration_date=at + 1.0, **kw)


def wrong_modality_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, modality="vibration", **kw)


def wrong_unit_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, unit="kelvin", **kw)


def tampered_hash_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    return _cert(at, calibration_file_sha256="f" * 64, **kw)


# aliases
make_valid_cert = valid_certificate
make_expired_cert = expired_certificate
make_not_yet_valid_cert = not_yet_valid_certificate
make_wrong_modality_cert = wrong_modality_certificate
make_wrong_unit_cert = wrong_unit_certificate
make_tampered_hash_cert = tampered_hash_certificate


def valid_scalar_certificate(at: float = 0.0, **kw) -> SensorCertificate:
    base = dict(
        sensor_id="scalar-1",
        modality="temperature",
        unit="celsius",
        calibration_date=at - 10.0,
        valid_until=at + 10.0,
        noise_sigma=0.25,
        issuer="test-issuer",
        calibration_file_sha256="1" * 64,
        range_min=-5.0,
        range_max=5.0,
    )
    base.update(kw)
    return SensorCertificate(**base)


def thermal_frame(shape=(4, 4), value=20.0) -> np.ndarray:
    return np.full(shape, float(value), dtype=float)


def thermal_frame_valid(shape=(4, 4)) -> np.ndarray:
    return thermal_frame(shape, 20.0)


def thermal_frame_with_nan(shape=(4, 4)) -> np.ndarray:
    a = thermal_frame(shape, 20.0)
    a[0, 0] = float("nan")
    return a


def thermal_frame_wrong_shape() -> np.ndarray:
    return np.zeros((2, 2, 3), dtype=float)


def thermal_frame_out_of_range(shape=(4, 4)) -> np.ndarray:
    a = thermal_frame(shape, 100.0)
    return a


def scalar_window(n: int = 10) -> np.ndarray:
    return np.linspace(-1.0, 1.0, n)


def scalar_window_valid(n: int = 10) -> np.ndarray:
    return scalar_window(n)


def scalar_window_with_outlier(n: int = 10) -> np.ndarray:
    w = scalar_window(n).copy()
    w[0] = 10.0
    return w


# collection helpers
def all_certificates(at: float = 0.0) -> List[SensorCertificate]:
    return [
        valid_certificate(at),
        expired_certificate(at),
        not_yet_valid_certificate(at),
        wrong_modality_certificate(at),
        wrong_unit_certificate(at),
        tampered_hash_certificate(at),
    ]


def all_thermal_frames() -> List[np.ndarray]:
    return [
        thermal_frame_valid(),
        thermal_frame_with_nan(),
        thermal_frame_wrong_shape(),
        thermal_frame_out_of_range(),
    ]


__all__ = [
    "valid_certificate", "expired_certificate", "not_yet_valid_certificate",
    "wrong_modality_certificate", "wrong_unit_certificate", "tampered_hash_certificate",
    "make_valid_cert", "make_expired_cert", "make_not_yet_valid_cert",
    "make_wrong_modality_cert", "make_wrong_unit_cert", "make_tampered_hash_cert",
    "valid_scalar_certificate",
    "thermal_frame", "thermal_frame_valid", "thermal_frame_with_nan",
    "thermal_frame_wrong_shape", "thermal_frame_out_of_range",
    "scalar_window", "scalar_window_valid", "scalar_window_with_outlier",
    "all_certificates", "all_thermal_frames",
]
