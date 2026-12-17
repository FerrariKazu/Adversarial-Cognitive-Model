# R4h0 Final Decision

## Decision
NO-GO for independent validation and NO-GO for new learned model training at this time.

## Rationale
- The deterministic append-only evidence-memory prototype is implemented and passes all 9 retention tests.
- Development-only baselines show measurable incremental benefit over single-observation retrieval (e.g., best-individual / evidence-memory mAP improves from 0.9750 to 0.9948 at budget 2).
- However, fresh independent evaluation data with masks is not currently available: candidate sequences are sealed G5 holdout, reference sequences lack materialized masks/frame selections, and the R4g independent population must remain untouched.
- Development performance is already near ceiling (single-observation mAP 0.9750), leaving limited headroom and making independent claims unsafe.

## Allowed next work
- Prototype and development-only analysis only.
- Prepare independent masked data or harder query/evidence splits.
- Re-run R4h0 gates after independent data is available.

## Not allowed
- No neural training, no new learned embedding or projection, no R4g checkpoint tuning, no reuse of R4g independent population, no sealed R4f-C1/G5 access, no historical artifact changes.
