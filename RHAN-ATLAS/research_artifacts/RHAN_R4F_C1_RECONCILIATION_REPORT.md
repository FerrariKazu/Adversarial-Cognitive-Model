# RHAN-ATLAS R4f-C1 — Reconciliation Report

## Task A — Preserve and verify results

- All 9 R4f-C checkpoints verified against `RHAN_R4F_C_CHECKPOINT_INVENTORY.json`: **9/9 SHA-256 match**.
- EvidenceMemoryModel state-dict keys match the current corrected implementation in all 3 E checkpoints (22 keys each).
- No `_debug` attributes remain in `scripts/r4f_models.py`.
- Aggregate metrics recomputed from per-sequence outputs: **max difference 0.0** for all 10 result entries.
- Tests: `tests/test_r4f_evidence_memory.py` and `tests/test_r4e_b_gate.py` reported 17/17 pass.

## Task B — Population reconciliation

Discrepancy resolved: metadata reported 92 model-selection sequences, but there are 46 unique sequence IDs.

- Root cause: `model_selection_sequences = len(keys) // N_GLIMPSES` (368 // 4 = 92), conflating 4 glimpses with 8 frames per sequence. Per-sequence mappings correctly contain 46 unique IDs.
- Development population: 150 unique sequence IDs, 1200 frames, 8 frames/sequence.
- Fresh model-selection population: 46 unique sequence IDs, 368 frames, 8 frames/sequence.
- Training-curves metadata reported `frames_per_sequence = 4` (N_GLIMPSES), but actual frames per sequence is 8; 150 × 8 = 1200 frames, consistent with `train_frames = 1200`.
- Discrepancy is confined to metadata/reporting; no evidence of altered training or evaluation exposure.

## Task C — Performance reproduction

- B vs E MSE at 1/2/4 glimpses: E > B (worse) in all 3 seeds at all glimpse counts.
- E MSE4: 1.8723 / 1.8629 / 1.8476 vs B MSE4: 1.8493 / 1.8591 / 1.8418.
- C1 multi-glimpse improvement: LCB95 > 0 for A, B, D, E in all seeds.
- C3 first-glimpse retention: all ratios < 1.05 (E ≈ 0.95).
- C5 provenance: 100% valid, 0 evictions.
- C7 consistency: C1 holds in all seeds; group-bootstrap LCB95 > 0 in all seeds.
- C8 runtime: E 33.31–35.52 min/run; B 14.28–21.20 min/run; D 16.11–18.27 min/run (limit 15 min).

## Task D — Retrieval baseline validity

See `RHAN_R4F_C1_RETRIEVAL_VALIDITY_AUDIT.json`. Coverage-frequency baseline reaches 1.0 because it is constructed from the coverage masks that define retrieval correctness; it is an oracle-like diagnostic baseline, not a fair learned-retrieval comparator. Learned top-1 = 0.834 < 1.0; location-only = 0.939.

## Task E — Resource profiling

See `RHAN_R4F_C1_RESOURCE_PROFILE.json`. E is ~3.2× slower per frame than B (141.7 ms vs 44.6 ms), dominated by forward graph construction over the 1024-record evidence store. Optimization opportunities identified but not implemented.

## Conclusion

Historical results preserved and verified. NO_CANDIDATE outcome remains unchanged; replication stays sealed.
