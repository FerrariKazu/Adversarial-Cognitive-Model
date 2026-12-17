# G4 Recovery — Implementation Status (Proceed with All 4)

**Date:** 2026-12-04  
**Official G4 verdict:** FAIL (unchanged)

## Completed in this step
1. **P3 experimental path (isolated):** `scratch/g4_birth_recovery/p3_block.py`, `experimental` config in `scratch/g4_birth_recovery/config_experimental.py`; tests in `scratch/g4_birth_recovery/tests/test_p3.py` pass.
2. **T=1 cap (experimental):** config sets `assignment_cap=512`; canonical production config unchanged.
3. **P2 spec:** `RHAN-ATLAS/14_VALIDATION/G4_P2_FULL_LAG_MH_SPEC.md` defines complete target density and required state mutations.
4. **P4 optional layer:** forced-support floor variant in `scratch/g4_birth_recovery/p3_floor.py`; documented as optional, not standalone solution.

## Boundaries preserved
- No production inference changes.
- No canonical config/threshold/particle-budget changes.
- No official G4 gate rerun.
- No Git commits.

## Next owner decision
Authorize (a) promoting the experimental P3 path into a controlled gate run, or (b) further isolated P2 implementation and detailed-balance testing.