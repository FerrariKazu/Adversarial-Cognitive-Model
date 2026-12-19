# INTEGRATION_WP09 - Thermal and scalar-sensor adapters

## Modules
- `rhan/sensors/certificate.py`: `SensorCertificate`, `CertificateError`.
- `rhan/sensors/thermal.py`: `ThermalFrameAdapter`.
- `rhan/sensors/scalar.py`: `ScalarSensorAdapter`.
- `rhan/sensors/fixtures.py`: synthetic certs/frames/windows.

## How the ledger/pipeline should accept SensorObservation (Claude edits frozen files)
- A `SensorObservation` is an OBSERVATION with quality, never class evidence. It must not be
  appended to the evidence ledger directly.
- Conversion path: a consumer (e.g. an industrial head or a feature extractor) turns the
  observation's summary features into a feature vector, runs the existing encoder/head path,
  and only then - through `RecordFactory.make` + `Session.observe` - does a record reach the
  ledger, with provenance OBSERVED and a certificate id recorded in `CalibrationInfo`/
  `QualityAssessment` where applicable.
- The sensor certificate id should be stored on the observation and propagated to the
  `ObservationMeta.extra` / `QualityAssessment` of any derived evidence record.
- Reliability of sensor evidence stays `UNVALIDATED` until a prereg says otherwise; no
  certificate is issued by this WP.
- No new evidence route is invented here; reuse `RecordFactory` and `Session.observe`.

## Licence
No new dependency, model, dataset or vendored file. Standard library + numpy + torch only.
