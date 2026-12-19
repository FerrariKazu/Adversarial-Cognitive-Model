"""Sensor certificates: a sensor reading becomes evidence only when it carries one of these.

A ``SensorCertificate`` is SELF-ASSERTED JSON plus the SHA-256 of a calibration file.
It is NOT a cryptographic signature: there is no issuer signature and no chain of trust.
The certificate only records what an operator entered, and ``verify_calibration_file``
checks that a file matches the recorded hash.  ``is_valid(at)`` takes the evaluation time
as an explicit argument (it is never read from the wall clock inside hashed paths).
Strict JSON load/validate rejects malformed input with ``CertificateError``.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from rhan.core.errors import RHANError

MODALITIES = ("thermal", "temperature", "vibration", "pressure", "current", "other")

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

_UNIT_ALIASES = {
    "celsius": "celsius",
    "°c": "celsius",
    "degc": "celsius",
    "deg c": "celsius",
    "c": "celsius",
    "celsius (c)": "celsius",
    "kelvin": "kelvin",
    "k": "kelvin",
}


class CertificateError(RHANError, ValueError):
    """Raised when a sensor certificate is missing, malformed, expired or invalid."""


def normalise_unit(unit: Any) -> str:
    """Case-fold a unit string and fold common spellings of Celsius and Kelvin."""
    s = str(unit).strip().lower()
    return _UNIT_ALIASES.get(s, s)


def _parse_time(value: Any) -> float:
    """Convert a time value to epoch seconds (float).  Strings are parsed as ISO-8601."""
    if value is None:
        raise CertificateError("evaluation time is required")
    if isinstance(value, bool):
        raise CertificateError("evaluation time must not be a bool")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str):
        s = value.strip()
        try:
            return float(s)
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            raise CertificateError(f"cannot parse time value {value!r}")
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise CertificateError(f"unsupported time value type {type(value).__name__}")


def _jsonable_time(value: Any) -> Any:
    """Normalise a time value to a JSON-safe canonical value (float or ISO-8601 string)."""
    if isinstance(value, bool):
        raise CertificateError("time must not be a bool")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, str):
        s = value.strip()
        try:
            return float(s)
        except ValueError:
            pass
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    raise CertificateError(f"unsupported time value type {type(value).__name__}")


@dataclass(frozen=True)
class SensorCertificate:
    sensor_id: str
    modality: str
    unit: str
    calibration_date: Any
    valid_until: Any
    noise_sigma: float
    issuer: str
    calibration_file_sha256: str
    range_min: float
    range_max: float

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_id, str) or not self.sensor_id.strip():
            raise CertificateError("sensor_id must be a non-empty string")
        if self.modality not in MODALITIES:
            raise CertificateError(f"modality must be one of {MODALITIES}, got {self.modality!r}")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise CertificateError("unit must be a non-empty string")
        cd = _parse_time(self.calibration_date)
        vu = _parse_time(self.valid_until)
        if not (cd <= vu):
            raise CertificateError("calibration_date must not be after valid_until")
        # Canonicalise the two time fields to JSON-safe values.
        object.__setattr__(self, "calibration_date", _jsonable_time(self.calibration_date))
        object.__setattr__(self, "valid_until", _jsonable_time(self.valid_until))
        if not isinstance(self.noise_sigma, (int, float)) or isinstance(self.noise_sigma, bool):
            raise CertificateError("noise_sigma must be a number")
        if float(self.noise_sigma) < 0:
            raise CertificateError("noise_sigma must be >= 0")
        if not isinstance(self.issuer, str) or not self.issuer.strip():
            raise CertificateError("issuer must be a non-empty string")
        if not isinstance(self.calibration_file_sha256, str) or not _HEX64.match(self.calibration_file_sha256):
            raise CertificateError("calibration_file_sha256 must be a 64-hex-character sha256")
        if not isinstance(self.range_min, (int, float)) or isinstance(self.range_min, bool):
            raise CertificateError("range_min must be a number")
        if not isinstance(self.range_max, (int, float)) or isinstance(self.range_max, bool):
            raise CertificateError("range_max must be a number")
        if float(self.range_min) > float(self.range_max):
            raise CertificateError("range_min must be <= range_max")

    # ---- time handling
    @property
    def calibration_epoch(self) -> float:
        return _parse_time(self.calibration_date)

    @property
    def valid_until_epoch(self) -> float:
        return _parse_time(self.valid_until)

    def is_valid(self, at: Any) -> bool:
        """Return True iff the certificate covers the evaluation time ``at``."""
        try:
            t = _parse_time(at)
        except CertificateError:
            return False
        return self.calibration_epoch <= t <= self.valid_until_epoch

    # ---- serialisation
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        # Canonical JSON: sorted keys, compact separators, no default=str escape hatch.
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the canonical certificate JSON (the certificate id)."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @property
    def certificate_id(self) -> str:
        """Stable id derived from the certificate content hash."""
        return self.content_hash

    @classmethod
    def from_dict(cls, d: Any) -> "SensorCertificate":
        if not isinstance(d, dict):
            raise CertificateError("certificate must be a JSON object")
        allowed = {f.name for f in fields(cls)}
        unknown = set(d) - allowed
        if unknown:
            raise CertificateError(f"unknown certificate fields: {sorted(unknown)}")
        missing = allowed - set(d)
        if missing:
            raise CertificateError(f"missing certificate fields: {sorted(missing)}")
        try:
            return cls(**{k: d[k] for k in allowed})
        except CertificateError:
            raise
        except Exception as e:
            raise CertificateError(f"invalid certificate: {e}")

    @classmethod
    def from_json(cls, text: Any) -> "SensorCertificate":
        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8")
        if not isinstance(text, str):
            raise CertificateError("certificate JSON must be a string")
        try:
            d = json.loads(text)
        except (json.JSONDecodeError, ValueError) as e:
            raise CertificateError(f"invalid JSON: {e}")
        return cls.from_dict(d)

    @classmethod
    def load(cls, path: Any) -> "SensorCertificate":
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as e:
            raise CertificateError(f"cannot read certificate file {p}: {e}")
        return cls.from_json(text)

    def save(self, path: Any) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.to_json(), encoding="utf-8")

    # convenience aliases
    @classmethod
    def loads(cls, text: Any) -> "SensorCertificate":
        return cls.from_json(text)

    def dumps(self) -> str:
        return self.to_json()

    def verify_calibration_file(self, path: Any) -> bool:
        """Return True iff the sha256 of the file at ``path`` matches ``calibration_file_sha256``."""
        p = Path(path)
        try:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 16), b""):
                    h.update(chunk)
        except OSError:
            return False
        return h.hexdigest().lower() == self.calibration_file_sha256.lower()
