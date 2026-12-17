# MULMON_M2_PROVENANCE_AUDIT

## Ledger records retained

- Passive run (100-scene chunk): 2500 evidence records (5 episodes × 5 obs × 100 scenes), statuses: processed 1700, duplicated 800.
- Full 200-scene evaluation retained equivalent records across chunks.

## Replay consistency

- State snapshots (`lmbda`) stored by hash; hash verification passes (max abs diff 0.0).
- Under fixed RNG seed, original vs passive ledger: max state diff 0.0, max query recon diff 0.0 (10 scenes × 2 episodes).
- RNG state reference stored per record (hash). Full RNG state stored in state store for replay.

## Provenance limitations

- Ledger records which observations were received/processed/duplicated/skipped.
- State-before/after snapshots support restoration but do not identify which observation influenced individual latent dimensions or slots (coupled refinement).
- Slot identity is not supervised; Hungarian matching at evaluation only.
- Exact replay of query predictions requires RNG state restoration; otherwise latent sampling differs.

## Conclusion

Provenance and replay are reliable at the harness level for state restoration and observation history, not for per-dimension causal attribution.
