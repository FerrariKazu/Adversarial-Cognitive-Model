# HANDBACK WP09 - Thermal and scalar-sensor adapters (review rework)

Commit: `39e1050`.

## Files added/changed
- Added `tests/synthetic/test_sensors.py` (26 tests, written before code).
- Reworked `rhan/sensors/{certificate,thermal,scalar,fixtures,__init__}.py`.
- Added `SensorObservation` to `rhan/core/types.py`; `docs/dev/integration/INTEGRATION_WP09.md`.

## Public API
- `SensorCertificate` (strict JSON load/validate, `is_valid(at)`, `certificate_id` = SHA-256 of canonical certificate JSON; docstring states self-asserted JSON + calibration-file hash, NOT a cryptographic signature; canonical JSON uses sorted keys/compact separators without `default=str`).
- `ThermalFrameAdapter(*, encoder=None, head=None, heads=None, modality="thermal", unit="celsius")`; `process(frame, cert, *, at)` -> `ThermalResult`; `NoHeadForModality` returned when no modality head exists.
- `ScalarSensorAdapter(*, modality="temperature", unit="celsius")`; `process(window, cert, *, at)` -> `SensorObservation` with `certificate_id` propagated from certificate content hash.
- Removed alias methods and all `*args, **kwargs` swallowing; unknown arguments raise `TypeError`.

## Behaviour rules
- `at` is a required keyword argument; evaluation time is never defaulted to 0 and never read from the wall clock.
- One validation rule for both adapters: certificate modality and unit must match the adapter, else `CertificateError`; expired/not-yet-valid/missing/tampered-hash also `CertificateError`.
- Out-of-range values lower `quality` for both adapters (fraction in range for thermal; 1 - out-of-range fraction for scalar); non-finite values or wrong shape raise `CertificateError`.
- Encoder path verified against real `EncoderAdapter.tokens(x)` signature: `(cls (B,D), patches (B,N,D), intermediate)`, tested with a stand-in encoder. No silent RGB head reuse.
- Nothing generated reaches a ledger: adapters expose no ledger parameter; a tripwire test confirms no append and that passing `ledger=` is a `TypeError`.

## Tests
Command: `python3 -m pytest tests/synthetic/test_sensors.py -o addopts="" -p no:cacheprovider`
Result: 26 passed.
Combined focused run (sensors + realiad + loopmap + converse): 84 passed, 1 skipped.

## Not exercised
- No real thermal/scalar sensor data or real encoder weights; stand-in encoder only.
- No tensor sensor heads are trained or shipped; sensor evidence reliability remains UNVALIDATED.

## Licences
No new dependency, model, dataset or vendored file; standard library + numpy + torch only.

## Open questions
None.
