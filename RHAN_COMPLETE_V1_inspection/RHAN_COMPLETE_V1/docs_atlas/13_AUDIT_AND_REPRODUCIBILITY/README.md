# 13 — Audit and Reproducibility

## Provenance
Every value carries OBSERVED/INFERRED/PREDICTED/SIMULATED. Only OBSERVED appended to ledger.
PREDICTED (W4), SIMULATED (W7), controller proposals structurally refused (LeakageError).

## Hashing
Config hash (identity), stage input digests, manifest digests, checkpoint SHA-256 sidecars,
export bundle MANIFEST.sha256.

## Vault
Sealed-partition freezes and looks, hash-chained ledger, external anchor. One look per gate.

## Blockers
Open blockers bind at final-test scope. Declaring resolved recorded as user's word, not verified.

## Leakage guards
Ground-truth masks refused in production; oracle never in ledger; tested (leakage suite).
