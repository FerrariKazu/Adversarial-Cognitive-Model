# G5 OSF Update Checklist (before holdout opening)

**Registration:** https://osf.io/exfwh/ (CC0, DOI osf.io/exfwh)
**Action required:** Use the OSF "Update" button to amend the registered plan so it matches what was actually run.
**Owner/custodian:** Youssef Mekky · signature "Mekky provided"

## Items to update

1. **Sample size:** 289 (sealed confirmatory population after H-2 near-duplicate audit; 27 of the 316 reserved removed). Replaces the unresolved/null sample size.
2. **MDE + power statement:** based on expansion pilot variance (SE ≈ 0.0297 at 100-sequence scale):
   - Power at n=289 to clear LCB>+0.10: ~86% (true Δ2=0.147), ~75% (0.14), ~53% (0.13), ~31% (0.12).
   - Required n for 80% power: 245 (Δ=0.147), 338 (0.14), 601 (0.13), 1353 (0.12).
   - Planning assumption Δ2 = 0.147; sensitivity range [0.12, 0.16].
   - An inconclusive Δ2 will be reported as underpowered with MDE, not as RHAN failing.
3. **Endpoint hierarchy (co-primary, NOT primary/secondary):** Under Option B, Δ1 (RHAN − prior-only) and Δ2 (RHAN − DINO prototype) are **co-primary** — the registered success criterion requires LCB95(Δ1) > +0.10 AND LCB95(Δ2) > +0.10. ECE (S-07) and Brier (S-08) are secondary. Neither co-primary endpoint is demoted to exploratory after observing results.
4. **Expansion pilot evidence:** 99 usable sequences / 790 frames acquired after the first registration (1 acquired sequence excluded for zero usable boxes). Disclose as pilot evidence collected post-registration (not part of the originally registered pilot). Under the REBUILT registered comparator (hash e8f4999606cd7503d2951a894ccd17998fbc6a98459bd961fa83ab149bfde6d4): Δ2 point ≈ 0.099, LCB95 ≈ 0.055 (does not clear +0.10 at pilot n). Note: the 0.1472/0.0983 figure came from a different checkpoint (rhan_head_trained.pt, fb3620e2...), not from DINO prototype construction; the prototype construction change (registered 79-seq vs non-registered 99-seq) moved Delta2 only 0.1006 -> 0.0996 for r3c. The freeze-recorded hash c9fa32d8... is stale and does not match any on-disk artifact.
5. **frame_manifest_sha256:** fill when the custodian builds the confirmatory frame manifest from the H-0 committed pool (pending H-8).
6. **Decision record:** proceed with 289 (owner decision 2026-12-06); better odds require additional sealed confirmatory sequences (expansion sequences cannot be reused).
7. **Task 7 limitation:** record as a limitation (does not block H-7); the "condition 2 fails under all conventions" statement referred to the old 20-sequence pilot and is not carried forward.

## H-8 trigger status

- **NOT issued.** Holdout NOT opened. H-7 freeze (NOT_FROZEN) must precede H-8 issuance and execution.

## Co-primary wording rule

Do NOT describe Δ1 as "primary" and Δ2 as "secondary" anywhere in the OSF update, freeze record, or prereg. They are co-primary under Option B. ECE/Brier are the only secondary endpoints.