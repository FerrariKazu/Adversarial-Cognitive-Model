"""WP09 - sensor adapters tests (CPU, no network, no real weights).

These tests are written first.  They define the public contract:
* certificate is self-asserted JSON plus a calibration-file hash, NOT a signature;
* every evaluation time is an explicit argument (never the wall clock);
* no/expired/not-yet-valid/wrong-modality/wrong-unit/tampered-hash -> CertificateError;
* out-of-range readings lower ``quality`` for both adapters; non-finite raises;
* adapters take explicit keyword-only arguments, unknown arguments raise TypeError;
* a sensor reading can never reach a ledger.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pytest

from rhan.core.errors import RHANError
from rhan.core.types import SensorObservation
from rhan.sensors import (
    CertificateError,
    NoHeadForModality,
    ScalarSensorAdapter,
    SensorCertificate,
    ThermalFrameAdapter,
    ThermalResult,
)
from rhan.sensors import fixtures


# ------------------------------------------------------------------------------------- certificate
def test_certificate_roundtrip_and_canonical_json():
    c = fixtures.valid_certificate(at=1000.0)
    text = c.to_json()
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    d = c.to_dict()
    assert set(d) == {
        "sensor_id", "modality", "unit", "calibration_date", "valid_until",
        "noise_sigma", "issuer", "calibration_file_sha256", "range_min", "range_max",
    }
    c2 = SensorCertificate.from_json(text)
    assert c2 == c
    assert c2.certificate_id == c.certificate_id
    assert len(c.certificate_id) == 64


def test_certificate_is_valid_uses_argument_not_wall_clock():
    old = fixtures.valid_certificate(at=1000.0)
    assert old.is_valid(1005.0)
    assert not old.is_valid(2000.0)
    # a certificate whose window is far in the past is still valid at its own window
    assert old.is_valid(1000.0)
    # and a window far in the future is not valid at 0
    future = fixtures.valid_certificate(at=time.time() + 10_000_000.0)
    assert not future.is_valid(1000.0)


def test_certificate_accepts_iso_strings_and_datetimes():
    c = SensorCertificate(
        sensor_id="s", modality="thermal", unit="celsius",
        calibration_date="2026-01-01T00:00:00Z",
        valid_until=datetime(2026, 1, 2, tzinfo=timezone.utc),
        noise_sigma=0.1, issuer="i", calibration_file_sha256="a" * 64,
        range_min=0.0, range_max=10.0,
    )
    assert c.is_valid("2026-01-01T12:00:00Z")
    assert not c.is_valid("2026-01-03T00:00:00Z")
    assert "Z" not in c.to_json()  # datetime is serialised to an ISO string, canonical JSON


def test_certificate_validation_errors_are_typed():
    with pytest.raises(CertificateError):
        fixtures.valid_certificate().from_dict({"sensor_id": "x"})
    with pytest.raises(CertificateError):
        SensorCertificate.from_json("{not json")
    with pytest.raises(CertificateError):
        fixtures.valid_certificate(at=0.0, range_min=5.0, range_max=-5.0)
    with pytest.raises(CertificateError):
        fixtures.valid_certificate(at=0.0, calibration_file_sha256="abc")
    assert issubclass(CertificateError, RHANError)


def test_certificate_calibration_file_hash_verification(tmp_path):
    p = tmp_path / "calib.json"
    p.write_text("{}", encoding="utf-8")
    import hashlib
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    c = fixtures.valid_certificate(at=0.0, calibration_file_sha256=h)
    assert c.verify_calibration_file(p)
    assert not fixtures.tampered_hash_certificate(at=0.0).verify_calibration_file(p)
    assert not c.verify_calibration_file(tmp_path / "missing.json")


# ------------------------------------------------------------------------------------- thermal
class _FakeEncoder:
    """Stand-in for EncoderAdapter.tokens: returns (cls, patches, intermediate)."""

    def __init__(self, dim=4):
        self.dim = dim
        self.calls = []

    def tokens(self, x):
        import torch
        B, C, H, W = x.shape
        self.calls.append(tuple(x.shape))
        cls = torch.ones((B, self.dim), dtype=torch.float32)
        patches = torch.zeros((B, H * W, self.dim), dtype=torch.float32)
        return cls, patches, []


def test_thermal_valid_frame_features_and_no_rgb_head_reuse():
    enc = _FakeEncoder()
    ad = ThermalFrameAdapter(encoder=enc)
    frame = fixtures.thermal_frame_valid((8, 8))
    res = ad.process(frame, fixtures.valid_certificate(at=0.0), at=0.0)
    assert isinstance(res, ThermalResult)
    assert res.certificate.sensor_id == "sensor-1"
    assert res.features is not None and res.features.shape == (1, 4)
    assert res.pseudo_image.shape == (8, 8, 3)
    assert res.logits is None
    assert isinstance(res.no_head, NoHeadForModality)
    assert res.quality == pytest.approx(1.0)
    assert enc.calls == [(1, 3, 8, 8)]


def test_thermal_uses_head_only_when_registered_for_modality():
    class Head:
        def logits_np(self, x):
            return np.ones((x.shape[0], 3), dtype=float)

    enc = _FakeEncoder()
    ad = ThermalFrameAdapter(encoder=enc, heads={"thermal": Head()})
    res = ad.process(fixtures.thermal_frame_valid(), fixtures.valid_certificate(at=0.0), at=0.0)
    assert res.no_head is None
    assert res.logits.shape == (1, 3)


@pytest.mark.parametrize("cert,at", [
    (fixtures.valid_certificate(at=0.0), None),
    (fixtures.expired_certificate(at=0.0), 0.0),
    (fixtures.not_yet_valid_certificate(at=0.0), 0.0),
    (fixtures.wrong_modality_certificate(at=0.0), 0.0),
    (fixtures.wrong_unit_certificate(at=0.0), 0.0),
])
def test_thermal_bad_certificates_rejected(cert, at):
    ad = ThermalFrameAdapter()
    if at is None:
        with pytest.raises(TypeError):
            ad.process(fixtures.thermal_frame_valid(), cert)  # ``at`` is required
    else:
        with pytest.raises(CertificateError):
            ad.process(fixtures.thermal_frame_valid(), cert, at=at)


def test_thermal_non_finite_or_wrong_shape_rejected():
    ad = ThermalFrameAdapter()
    cert = fixtures.valid_certificate(at=0.0)
    with pytest.raises(CertificateError):
        ad.process(fixtures.thermal_frame_with_nan(), cert, at=0.0)
    with pytest.raises(CertificateError):
        ad.process(fixtures.thermal_frame_wrong_shape(), cert, at=0.0)
    with pytest.raises(CertificateError):
        ad.process(np.zeros((0, 4)), cert, at=0.0)


def test_thermal_out_of_range_lowers_quality_not_raises():
    ad = ThermalFrameAdapter()
    cert = fixtures.valid_certificate(at=0.0)  # range -10..50
    res = ad.process(fixtures.thermal_frame_out_of_range((4, 4)), cert, at=0.0)
    # every pixel is out of range -> quality 0, no exception
    assert res.quality == pytest.approx(0.0)
    mixed = np.full((4, 4), 20.0)
    mixed[0, 0] = 100.0  # 1 of 16 out of range
    res2 = ad.process(mixed, cert, at=0.0)
    assert res2.quality == pytest.approx(15.0 / 16.0)


def test_thermal_deterministic():
    ad = ThermalFrameAdapter()
    cert = fixtures.valid_certificate(at=0.0)
    frame = fixtures.thermal_frame_valid((6, 6))
    a = ad.process(frame, cert, at=0.0).pseudo_image
    b = ad.process(frame.copy(), cert, at=0.0).pseudo_image
    assert np.array_equal(a, b)


# ------------------------------------------------------------------------------------- scalar
def test_scalar_features_and_certificate_id():
    ad = ScalarSensorAdapter()
    cert = fixtures.valid_scalar_certificate(at=0.0)
    win = np.array([0.0, 1.0, 2.0, 3.0])
    obs = ad.process(win, cert, at=0.0)
    assert isinstance(obs, SensorObservation)
    assert obs.mean == pytest.approx(1.5)
    assert obs.std == pytest.approx(np.std(win))
    assert obs.slope == pytest.approx(1.0)
    assert obs.range == pytest.approx(3.0)
    assert obs.out_of_range_fraction == pytest.approx(0.0)
    assert obs.quality == pytest.approx(1.0)
    assert obs.certificate_id == cert.certificate_id
    assert obs.certificate_id is not None
    assert obs.noise_sigma == pytest.approx(0.25)
    assert obs.noise == pytest.approx(0.25)


@pytest.mark.parametrize("cert", [
    fixtures.expired_certificate(at=0.0),
    fixtures.not_yet_valid_certificate(at=0.0),
    fixtures.wrong_modality_certificate(at=0.0),
    fixtures.wrong_unit_certificate(at=0.0),
])
def test_scalar_bad_certificates_rejected(cert):
    ad = ScalarSensorAdapter()
    with pytest.raises(CertificateError):
        ad.process(fixtures.scalar_window_valid(), cert, at=0.0)


def test_scalar_requires_at_and_rejects_unknown_kwargs():
    ad = ScalarSensorAdapter()
    cert = fixtures.valid_scalar_certificate(at=0.0)
    with pytest.raises(TypeError):
        ad.process(fixtures.scalar_window_valid(), cert)
    with pytest.raises(TypeError):
        ad.process(fixtures.scalar_window_valid(), cert, at=0.0, bogus=1)
    with pytest.raises(TypeError):
        ScalarSensorAdapter(bogus=1)


def test_scalar_non_finite_rejected_and_out_of_range_lowers_quality():
    ad = ScalarSensorAdapter()
    cert = fixtures.valid_scalar_certificate(at=0.0)  # range -5..5
    with pytest.raises(CertificateError):
        ad.process(np.array([0.0, float("nan")]), cert, at=0.0)
    win = np.array([0.0, 100.0])  # 1 of 2 out of range
    obs = ad.process(win, cert, at=0.0)
    assert obs.out_of_range_fraction == pytest.approx(0.5)
    assert obs.quality == pytest.approx(0.5)


def test_scalar_deterministic():
    ad = ScalarSensorAdapter()
    cert = fixtures.valid_scalar_certificate(at=0.0)
    w = fixtures.scalar_window_valid()
    a = ad.process(w, cert, at=0.0).to_dict()
    b = ad.process(w.copy(), cert, at=0.0).to_dict()
    assert a == b


# ------------------------------------------------------------------------------------- side effects
def test_no_ledger_side_effects_tripwire():
    class TripwireLedger:
        head = ""
        entries = []

        def __init__(self):
            self.append_calls = 0

        def append(self, *a, **k):
            self.append_calls += 1
            raise AssertionError("a generated sensor observation must never reach a ledger")

    trip = TripwireLedger()
    ad_t = ThermalFrameAdapter()
    ad_s = ScalarSensorAdapter()
    cert_t = fixtures.valid_certificate(at=0.0)
    cert_s = fixtures.valid_scalar_certificate(at=0.0)
    # The adapters expose no ledger parameter at all: passing one is a TypeError.
    with pytest.raises(TypeError):
        ad_t.process(fixtures.thermal_frame_valid(), cert_t, at=0.0, ledger=trip)
    with pytest.raises(TypeError):
        ad_s.process(fixtures.scalar_window_valid(), cert_s, at=0.0, ledger=trip)
    # Processing normally does not touch the tripwire either.
    ad_t.process(fixtures.thermal_frame_valid(), cert_t, at=0.0)
    ad_s.process(fixtures.scalar_window_valid(), cert_s, at=0.0)
    assert trip.append_calls == 0
    assert trip.entries == []


def test_alias_methods_removed():
    ad_t = ThermalFrameAdapter()
    ad_s = ScalarSensorAdapter()
    for name in ("adapt", "run", "transform", "convert", "handle", "to_logits", "encode"):
        assert not hasattr(ad_t, name), name
    for name in ("adapt", "run", "process_window", "summarize", "transform"):
        assert not hasattr(ad_s, name), name


def test_fixtures_are_deterministic_and_cover_required_cases():
    assert len(fixtures.all_certificates(0.0)) >= 6
    assert len(fixtures.all_thermal_frames()) >= 4
    assert np.array_equal(fixtures.scalar_window_valid(), fixtures.scalar_window_valid())
