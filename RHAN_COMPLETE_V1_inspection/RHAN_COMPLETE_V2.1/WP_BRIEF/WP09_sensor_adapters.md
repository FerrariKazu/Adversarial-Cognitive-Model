# WP09 - Thermal and scalar-sensor adapters, certificate-gated (D-190..199) - NOT design-first

Read first: `00_MASTER_BRIEF.md`; `docs/INDUSTRIAL_DATA_COLLECTION_SPEC.md`; `rhan/core/types.py` (EvidenceRecord, ObservationMeta, QualityAssessment); `rhan/core/provenance.py`; `rhan/evidence/` (READ ONLY - do not edit);
`rhan/api/pipeline.py`.

## Goal
Let RHAN accept non-RGB observations from industrial sensors without lowering its evidence standard: a sensor reading becomes evidence only when it carries a valid SENSOR CERTIFICATE. No certificate or an expired/invalid one -> the reading
is rejected with a typed error and NOTHING reaches the ledger. Reliability of sensor evidence stays "UNVALIDATED" until a prereg says otherwise.

## Deliverables (new files)
1. `rhan/sensors/certificate.py`: `SensorCertificate` (sensor_id, modality {thermal, temperature, vibration, pressure, current, other}, unit, calibration_date, valid_until, noise_sigma, issuer, calibration_file_sha256,
   range_min, range_max), strict JSON load/validate, `is_valid(at)` (the evaluation time is passed in, never read from the wall clock inside hashed paths), `CertificateError`.
2. `rhan/sensors/thermal.py`: `ThermalFrameAdapter`: temperature map (H,W, Celsius) -> range-checked, per-certificate normalised pseudo-image -> the SAME encoder path as RGB (encoder passed in) -> per-view logits input for the existing head
   IF a head exists for that modality; otherwise returns `NoHeadForModality` (typed), never reuses the RGB head silently.
3. `rhan/sensors/scalar.py`: `ScalarSensorAdapter`: scalar/time-series window -> summary features (mean, std, slope, range, out-of-range fraction) -> a `SensorObservation` with a certificate-derived noise level. It produces
   OBSERVATIONS (with quality), not class evidence; a consumer converts them to evidence only through an existing, reviewed path (document this in the handback; do not invent a new evidence route).
4. `rhan/sensors/fixtures.py`: synthetic certificates (valid, expired, wrong unit, tampered hash) and synthetic thermal frames/scalar windows.
5. `docs/dev/integration/INTEGRATION_WP09.md`: how the ledger/pipeline should accept `SensorObservation` (Claude edits the frozen files).

## Tests (write first)
valid cert accepted; expired / not-yet-valid / wrong modality / wrong unit / tampered calibration hash / out-of-range reading -> typed rejection and zero side effects; evaluation time is an argument; thermal frame with NaN or wrong shape rejected;
no silent reuse of RGB head; deterministic features; nothing generated enters a ledger (a tripwire ledger object that fails on append is passed through all paths); no network; Windows-safe paths.

## Out of scope
Real sensor drivers, calibration procedures, training heads, any change to evidence/ledger code.
