# RHAN_M5_CONFLICT_DIAGNOSTICS

## Controlled diagnostic mechanism
- `inject_conflict()` in `MulMON_REPRODUCTION/m5.py` produces controlled conflict observations:
  - unrelated scene
  - incorrect viewpoint metadata
  - altered appearance
  - corrupted segmentation (where available)
- Every injected observation is retained in the ledger with provenance of injection.
- Graph records competing evidence; recurrent state/predictions change measured where data available.

## Status
- Mechanism implemented and unit-tested on synthetic candidates.
- Natural semantic contradiction detection not claimed.
- Full evaluation blocked by data (no GQN-Jaco population).

## Distinctions preserved
- Image corruption vs reconstruction difficulty vs viewpoint novelty vs injected scene inconsistency.
