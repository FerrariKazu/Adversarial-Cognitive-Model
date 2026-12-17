# H-6 Evaluator Manifest Membership — bootstrap.py and detector.py

**Date:** 2026-12-05
**Manifest:** `RHAN-ATLAS/14_VALIDATION/G5_EVALUATOR_MANIFEST.json` (root `638458ca…` after recompute 2026-12-05; previously `0657f33b…`, status UNFROZEN)

## Findings

| File | In H-6 manifest? | Group | Manifest sha256 | Current sha256 | Stale? |
|---|---|---|---|---|---|
| `rhan_atlas/evaluation/bootstrap.py` | **YES** | evaluator_sources | `ac261abb1d77f6559428f5fb62aafa22ad2bb464aaf89b773dba720daf396c1a` | `4d038b527e9330a006685be1e3b8f85aafacae550c18cf3299fe20919b34a490` | **YES** (DEFAULT_RESAMPLES 1000→10000) |
| `rhan_atlas/training/detector.py` | **NO** | (not listed) | n/a | `bf4eb5e626b9e83d4e55974e740dc4ec9967891a9ffd07483e60da5680a36768` | n/a |

## Consequences

1. `bootstrap.py` is inside the H-6 evaluator freeze. Changing `DEFAULT_RESAMPLES` from 1000 to
   10000 (Decision 1) **invalidates the manifest root hash** `0657f33b…`. This requires an
   owner-signed amendment record and a re-freeze before the manifest can be cited as frozen.
2. `detector.py` is **not** inside the H-6 manifest, so the `max_iter` 50→200 change does not
   affect the evaluator manifest root. It does affect calibration (secondary endpoints) and is
   recorded in the frozen calibration artifact code hash.
3. Hashes must be recomputed **last**, after all code changes are final. The current manifest
   root is stale and must not be cited as frozen.

## Action required before H-7

- Owner-signed amendment record for the bootstrap.py change (DEFAULT_RESAMPLES 1000→10000).
- Re-run `scripts/build_g5_evaluator_manifest.py` (or equivalent) to regenerate the manifest
  with the new bootstrap.py hash and recompute the root.
- Independent recomputation of the headline numbers.
PY