# ADR-017 — Assignment Proposal Contract (Posterior vs Uniform) — APPROVED

**Status:** APPROVED (Option A) · **Date:** 2026-12-04 · **Approval recorded:** 2026-12-04 (owner, via G4 closure decision)
**Supersedes (in effect):** the proposal-contract ambiguity in AI-007
**Register entry:** AI-007 (CONFIRMED DEFECT — contract not frozen; arithmetic correct on both sides)
**Forensic basis:** `14_VALIDATION/WAVE_02_C1_G4_FORENSIC_REPORT.md` §4, §9.2, §11.2
**Canonical ADRs touched:** none (new ADR; no existing ADR rewritten)

## Context

`IMPORTANCE_WEIGHTING.md` v1.1 specifies a **uniform assignment proposal**
`q_a(a) = 1/K_actual` with an explicit `+log K_actual` correction in the weight
increment. Production (`rhan_atlas/belief/filter.py`) samples one assignment from
the **normalized assignment posterior** `q_a(a) = p(a|T) p(z|a) / Z` and sets
the assignment term of the increment to `log Z` (with `k_actual = 1`). The
`rhan_atlas/inference/weights.py` docstring still describes the uniform proposal.
Both samplers target the same posterior; they differ in variance structure and in
whether resampling/MH ever trigger (posterior proposal: T=1 never; uniform: per
the ESS rule). The weight audit confirms the production arithmetic to
`2.84e-14`, so this is a **contract freeze problem, not an arithmetic defect**.

A second, mechanically coupled ambiguity is the Γ term:
`IMPORTANCE_WEIGHTING.md` §2 lists a standalone `+ log p(Γ_t | Γ_{t-1})`. Under
the posterior proposal this term must be **omitted** (it cancels because
`q_Γ = p(Γ|Γ_prev)`); under the uniform proposal it must be **kept** with an
explicit `q_Γ` statement. As written (no `q_Γ`), the normative equation is the
ratio of target and proposal under neither contract (register AI-007, derivation
D.2).

## Decision required (owner)

Choose exactly one of the following. The choice is frozen by ADR; the other
option is not silently mixed into a run.

### Option A — Freeze the posterior proposal (RECOMMENDED)

- `q_a(a) = p(a|T) p(z|a) / Z`, `log w += log Z`, `k_actual = 1`.
- Amend `IMPORTANCE_WEIGHTING.md` to state the posterior proposal, drop the
  cancelled `x`, `c`, and Γ terms explicitly (no standalone
  `+ log p(Γ_t | Γ_{t-1})`), and remove the `+log K_actual` correction.
- Fix the `weights.py` docstring to match (documentation-only code change).
- No change to `filter.py` (already implements this contract; verified to
  `2.84e-14`).
- Restate ESS/resampling/MH expectations: at T=1 all particles receive the same
  `Z`, so `ESS = N` exactly and resampling/MH never trigger by construction.
  G4 must exercise the contract by construction via a **forced-resampling
  diagnostic mode** (already used in the ablation of §6.1/§6.2 of the forensic
  report), reported separately as a diagnostic, not as the gate result.
- V-09 (rejuvenation) is then exercised at T=2 and in the diagnostic mode.

### Option B — Restore the uniform proposal

- `q_a(a) = 1/K_actual`, `log w += log π_a − log q_a` with the explicit
  `+log K_actual` correction; `k_actual = K_actual`.
- Change `filter.py` to sample uniformly over the enumerated assignments and set
  `k_actual = K_actual` (or `len(result.assignments)`), and keep the Γ term
  with an explicit `q_Γ = p(Γ|Γ_prev)` statement.
- Amend `IMPORTANCE_WEIGHTING.md` only to add the `q_Γ` statement (the rest
  already describes this contract).
- This activates resampling/MH at T=1 and changes the variance structure; G4
  must be re-run after the change. The effect on G4 KL is an open hypothesis
  (forensic report §10) and must be measured, not assumed.

## Recommendation

Option A is recommended because (1) it is what production implements and has been
verified to `2.84e-14` against the independent exact reference, (2) it requires
no change to inference code (only the normative document and a docstring), and
(3) it avoids an unmeasured change to the variance structure before the MH
target domain is closed. Its cost is that T=1 does not exercise resampling/MH,
which is addressed by the forced-resampling diagnostic requirement in Option A.

Option B is defensible and may be preferred if the owner wants T=1 to exercise
the resampling/MH path by construction; it is a larger, unverified change and
must be followed by a full G4 rerun.

## Consequences (either option)

- A single proposal contract is frozen; `IMPORTANCE_WEIGHTING.md`, `weights.py`,
  and `filter.py` agree.
- The Γ term is unambiguous under the frozen contract.
- G4 evidence generated under the frozen contract is the only admissible
  evidence; the pre-freeze runs (`g4_flrbpf_kl_report.json`,
  `g4_flrbpf_kl_report_after_c1c.json`) remain historical diagnostics.
- No threshold, particle budget, or gate verdict changes.

## Required actions (after approval)

1. Edit `IMPORTANCE_WEIGHTING.md` per the chosen option (normative amendment).
2. Fix `rhan_atlas/inference/weights.py` docstring per the chosen option.
3. If Option B: implement uniform sampling + `k_actual` in `filter.py`; add
   tests.
4. Record the decision in `VERIFICATION_LOG.md` and `ARCHITECTURAL_INCONSISTENCY_REGISTER.md`
   (close AI-007).
5. Re-run G4 under the frozen contract (see `G4_CORRECTNESS_CLOSURE_REPORT.md` §5).

## Approval record

Owner approved **Option A (posterior proposal)** on 2026-12-04. The required
actions below are now authorised. Option B is rejected for this programme.

## Required actions (now authorised)

1. Amend `IMPORTANCE_WEIGHTING.md` to the posterior proposal (done in this pass).
2. Fix `rhan_atlas/inference/weights.py` docstring to match production (done in
   this pass).
3. No change to `filter.py` (already implements the frozen contract).
4. Record the decision in `VERIFICATION_LOG.md` and close AI-007 in
   `ARCHITECTURAL_INCONSISTENCY_REGISTER.md`.
5. Re-run G4 under the frozen contract (see closure report §5).
