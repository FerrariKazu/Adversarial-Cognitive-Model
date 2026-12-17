# G5 Holdout Reservation — H-0 Rule Draft and Candidate Pool

**Status:** **DRAFT — NOTHING RESERVED · NOTHING SEALED · AUDIT NOT PERFORMED** ·
**R-04 RECLASSIFIED (custody controls outstanding, custodian not named)** · **D-14 AMENDMENT PROPOSED (not approved)** · **NO CUSTODIAN NAMED** · **LABELS NEVER OPENED** ·
**G5 NOT RUN** · **G4 FAIL (unchanged)** · **U-01 OPEN** · **Wave 4 BLOCKED** ·
**ADR-016 PROPOSED** · **No sequence is confirmatory-eligible**
**Date:** 2026-11-28
**Artifact:** `14_VALIDATION/G5_HOLDOUT_POOL_DRAFT.json`
(root `f6dd96af72f7cf78e7eef66acc410517a14d99bb8b86a136fb9c8357784a8580`)
**Rule:** `h0-category-stratified-canonical-id-v1` (`rhan_atlas/data/holdout_pool.py`)
**Inputs:** local metadata only — the CO3D v2 sequence inventory, the exposure
classification, the quarantine registry, and the official annotation shards' `set_lists`
members. No image, mask, label or model output was read.

This document does what can be done without authorization: it verifies the inventory,
resolves the upstream source of the test partition, reconciles exposure and quarantine,
computes the nominal candidate pool per category, and writes down the H-0 rule precisely
enough that it can be frozen. It does **not** reserve, audit, seal, acquire or open a
holdout, and it records no custodian.

---

## 1. What this is not

| Claim | True? | Why |
|---|---|---|
| A holdout exists | **No** | no sequence is reserved; `G5_AUTHORIZATION_REGISTRY.json` has no `confirmatory_holdout` record |
| Sequences are reserved | **No** | reserving is H-1, gated on H-0 and a named custodian (R-04's institutional aspect is no longer a separate gate); the artifact is a candidate list |
| The pool is sealed | **No** | `seal_holdout` refuses without an authorization record and a frozen preregistration hash |
| The pool is audit-clean | **Unknown, untested** | the near-duplicate audit (H-2) needs images; only metadata exists locally |
| The pool is confirmatory-eligible | **No** | every sequence retains `confirmatory_eligible: false`; three further conditions are unmet |
| Labels were seen | **No** | no annotation for any partition exists in the repository |
| Capacity equals eligibility | **No** | §4 and `G5_HOLDOUT_FEASIBILITY_REPORT.md` §2–§4 show the gap explicitly |

The artifact's verifier rejects any attempt to flip `reserved`, `sealed` or
`confirmatory_eligible`, or to cite an authorization record, so a draft cannot be
mistaken for a reservation.

## 2. Test-partition source — the 436/446 discrepancy is resolved

**Authoritative source.** CO3D v2 release `co3dv2_231130`, annotation-only shards
`<category>_000.zip` acquired 2026-11-24 (nine under
`research/stage1d_m2_expanded_pilot_execution_v1/metadata/`, banana under `data/co3d/`;
the artifact records the archive path and the SHA-256 of each member it read). The test
partition is the `test` key of `set_lists/set_lists_fewview_test.json` inside each shard.

**What the local proxy did.** The inventory's `split_proxy` column calls a sequence
`test` when it appears in _any_ `*_test*` set list. CO3D ships, per category, a
`set_lists_manyview_test_0.json` holding **exactly one sequence**, listed under all three
of `train`/`val`/`test` keys of that file. Those ten sequences are in no few-view split.
The proxy therefore added exactly one sequence per category — the constant +1 that D-14
could not explain.

| Category | Authoritative few-view test | Proxy test | Proxy-only (in `manyview_test_0`) | Authoritative-only |
|---|---:|---:|---|---:|
| apple | 50 | 51 | `540_79043_153212` | 0 |
| banana | 50 | 51 | `610_96665_193716` | 0 |
| bottle | 50 | 51 | `618_100690_201667` | 0 |
| bowl | 20 | 21 | `602_93517_186985` | 0 |
| cake | 48 | 49 | `472_66839_131490` | 0 |
| cup | 50 | 51 | `575_84340_166477` | 0 |
| donut | 28 | 29 | `492_70706_137521` | 0 |
| orange | 50 | 51 | `592_89298_179294` | 0 |
| sandwich | 40 | 41 | `432_61184_119599` | 0 |
| vase | 50 | 51 | `501_72100_140329` | 0 |
| **total** | **436** | **446** | **10** | **0** |

Every proxy-only sequence is exclusive to its category's `manyview_test_0` file; the
artifact records those member/split locations and the builder refuses to proceed if that
stops being true. The per-category authoritative and proxy ID lists are recorded in the
artifact (`split_definition.test_sequences`, `reconciliation.proxy_test_sequences`), so
the sets can be checked without re-reading the shards.

**Which count is right.** `436` is the authoritative few-view test partition, and it is
exactly D-14's recorded number. The ten `manyview_test_0` sequences belong to a different
CO3D evaluation protocol and are the only long (~100 annotated frame) sequences in the
whole test population; admitting them would mix protocols and would inflate every frame
threshold in §4. They are therefore **excluded from the H-0 universe and reported as a
documented reserve**, named individually above. Using them would need an explicit owner
decision, and it would be a data-selection decision that must be recorded before any
reservation — not a silent capacity top-up.

**Exposure verification.** All 120 exposed test sequences lie in the authoritative
partition (apple 20, bottle 20, ten others 10), so exposure is unaffected by the
correction: proxy and authoritative agree at 120, and none of the ten proxy-only
sequences is exposed. The historical exposure ledger therefore corroborates the
resolution rather than the proxy count.

**Candidate counts after removing the 120 exposed sequences:** 316 free sequences
(apple 30 · banana 40 · bottle 30 · bowl 10 · cake 38 · cup 40 · donut 18 · orange 40 ·
sandwich 30 · vase 40), exactly D-14's 316. The 446-based figures used earlier in this
draft (326 / 204 / 134) are superseded and must not be quoted.

## 3. Inventory, exposure and quarantine reconciliation

`research/stage1d_m1_approval_capacity_v1/co3d_exact_sequence_inventory.csv`
(SHA-256 `4b1b54dd…4c5a09`) — re-checked here, independently of the file's own summary:

| Check | Result |
|---|---|
| Rows | 36,507 |
| Distinct `(category, sequence_id)` pairs | 36,507 — no duplicates |
| Sequence IDs reused across categories | 0 |
| Categories | 51 |
| Split proxy | train 31,834 · dev 2,586 · test 2,086 · unknown 1 |
| Rows where 8-frame eligibility is asserted without 6-frame eligibility | 0 |
| `valid_frames` consistent with the 6-/8-frame flags outside Stage 1C overlaps | 0 mismatches (36,008 rows) |

Exposure and quarantine:

| Check | Result |
|---|---|
| Exposed sequences in the classification artifact | 1,019 (`root_sha256` `27952056…e1ee0`) |
| Exposed sequences in the authoritative test partition | 120 — matches D-14's 20 apple + 20 bottle + 10 × 8 |
| Quarantined sequences | 2 — `12_104_640` (apple), `120_14058_28338` (orange) |
| Quarantined sequences in the nominal free pool | **0** |
| Quarantined sequences in the test partition at all | 0 — both are `dev` rows and both are already exposed; the check still runs and fails closed |

Order of exclusion in `build_candidate_pool`, each count recorded separately in the
artifact for the `any` pool: outside the authoritative test partition 6,450 (6,440 rows
whose `split_proxy` is not test plus the 10 `manyview_test_0` rows), exposed 120,
quarantined 0, metadata-ineligible 0, unknown category 29,621. In authoritative mode the
`not_test_split` counter stays 0 by construction; the 6,450 is reported as
`not_authoritative_test`. Quarantine is not the binding constraint here, but the check is
not optional: it is the same `require_clear` obligation the F2 quarantine failure
created, and it must run on every future manifest build.

## 4. Nominal candidate pool by category

Computed from the authoritative partition, without consultation of any model output:

| Category | all free | ≥ 3 frames | ≥ 4 | ≥ 5 | ≥ 6 | ≥ 8 | ≥ 10 | ≥ 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| apple | 30 | 30 | 25 | 19 | 15 | 9 | 1 | 0 |
| banana | 40 | 40 | 37 | 30 | 24 | 13 | 2 | 0 |
| bottle | 30 | 30 | 27 | 24 | 21 | 16 | 6 | 0 |
| bowl | 10 | 10 | 10 | 10 | 9 | 4 | 3 | 1 |
| cake | 38 | 38 | 32 | 28 | 24 | 14 | 5 | 0 |
| cup | 40 | 40 | 33 | 27 | 22 | 15 | 3 | 0 |
| donut | 18 | 18 | 16 | 11 | 10 | 7 | 3 | 0 |
| orange | 40 | 40 | 36 | 28 | 23 | 17 | 5 | 0 |
| sandwich | 30 | 30 | 27 | 23 | 22 | 13 | 4 | 0 |
| vase | 40 | 40 | 35 | 29 | 24 | 16 | 5 | 0 |
| **total** | **316** | **316** | **278** | **229** | **194** | **124** | **37** | **1** |

"All free" is the whole population: every authoritative free test sequence has 3–12
annotated frames (median 6, total 2,040 frames), because the few-view protocol lists only
a sparse sample of each capture (median span 153 frames, median 145 unlisted frames
between samples). The `≥ 6`/`≥ 8` columns are the `six_frame`/`eight_frame` pools in the
artifact; the other floors appear in `frame_thresholds`. All counts are **pre-audit
metadata capacity**: not image decode, not quality eligibility, not a duplicate verdict.

The artifact marks `capacity_decision.d14_minimum_met_at_all_categories` = `["3","4","5"]`
— i.e. D-14's ten-per-category floor is cleared by metadata only at floors of five frames
or fewer, and only because bowl has exactly ten free sequences and loses one at six.

## 5. What decides D-14 viability

D-14's decision point is explicit: *"if the audited pool has fewer than 10 sequences in any
category, D-14 is reopened **before training**"*. The frame floor and the audit interact
directly:

| Floor | Bowl | Donut | Balanced n per category ≤ | D-14 threshold met by metadata? |
|---|---:|---:|---:|---|
| ≥ 3 (protocol list) | 10 | 18 | 10 | yes, zero margin |
| ≥ 4 | 10 | 16 | 10 | yes, zero margin |
| ≥ 5 | 10 | 11 | 10 | yes, zero margin |
| ≥ 6 | 9 | 10 | 9 | **no** |
| ≥ 8 | 4 | 7 | 4 | **no** |
| ≥ 10 | 3 | 3 | 3 | **no** |

Bowl is the binding category at every floor, and it has **no spare sequence anywhere**:
a single duplicate-driven exclusion at floors 3–5 drops the design below D-14's minimum,
and at floors ≥ 6 it is already below. This document does not choose the floor and does
not reopen D-14 — both are the owner's, and
`G5_HOLDOUT_FEASIBILITY_REPORT.md` §2–§4 sets out the options with their consequences.

> **D-14 design amendment (proposed 2026-11-28, NOT OWNER-APPROVED).**
> `G5_D14_DESIGN_AMENDMENT.md` proposes six owner decisions: a primary ≥ 3-frame floor, a
> pre-declared ≥ 6-frame sensitivity population, exclusion of the ten `manyview_test_0`
> sequences, retention of all ten categories, reopening D-14's n = 100–200 / 10–20-per-category
> requirement in favour of unequal per-category counts constrained by post-audit capacity and
> a prospective power calculation, and an explicit stop condition. Under that proposal the
> binding constraint is **bowl's total capacity**, not the floor, and the design's sample size
> becomes a per-category vector rather than a single n. Nothing in this draft changes until the
> owner records the amendment.

> **G4 is not a G5-execution prerequisite.** G4 FAIL blocks *claiming* a G5 PASS under the
> cumulative acceptance rule; it does not block G5 execution. See
> `G5_CRITICAL_PATH_RECONCILIATION.md` §14 and `G5_D14_DESIGN_AMENDMENT.md` §D.2.

## 6. H-0 rule (draft — awaiting owner)

Deterministic, reproducible from metadata alone, and independent of model output:

1. **Universe.** Sequences in the **authoritative few-view test partition** (`test` key of
   `set_lists_fewview_test.json`, release `co3dv2_231130`), category in the ten binding
   categories, `sequence_id` absent from the exposure classification, and `sequence_id`
   absent from the quarantine registry. The `split_proxy` column is not the universe.
   The ten `manyview_test_0` sequences are outside the universe (§2) and may only be
   admitted by a recorded owner decision.
2. **Eligibility rule E.** One of `any` / `six_frame` / `eight_frame` — or any minimum
   frame floor recorded as an integer — chosen and recorded in the preregistration. E is
   applied after exposure and quarantine, never before.
3. **Order.** Ascending **numeric component order** of the sequence ID: split on `_`,
   compare as integer tuples (`38_1709_5104` precedes `171_18628_34226`); non-numeric IDs
   sort after numeric ones by byte order. Adopted here for reproducibility; not inherited
   from CO3D and to be confirmed when H-0 is signed.
4. **Seal the whole surviving pool**, not a subset. Auditing and sealing operate on
   everything the rule yields; only the evaluation subset is smaller.
5. **Evaluation subset = first *n* per category**, with *n* frozen at H-7. No category may
   be topped up from another category, and a category that cannot supply *n* fails the
   design instead of being truncated (`select_evaluation_subset` raises).
6. **Audit may only remove.** H-2 returns per-sequence verdicts; removals preserve order,
   and no sequence may be added or substituted.
7. **No images, labels, or outputs.** Pool construction reads metadata only. Any step that
   needs pixels is an H-1/H-2 act performed by the custodian under the custody chain (§D.1).

Status: **DRAFTED, NOT FROZEN.** H-0 takes effect only when the owner records it alongside
the D-14 amendment; this document has no authority to freeze anything. It is deliberately
not frozen: the frame floor (E) is undecided, and the 10-sequence reserve question is open.
`G5_D14_DESIGN_AMENDMENT.md` proposes E = ≥ 3 (primary) with ≥ 6 as a pre-declared
sensitivity population, and exclusion of the ten many-view sequences; **none of it is
approved**, so rule 2's `any`/`six_frame`/`eight_frame` options remain as they are.

## 7. Not done, and what it would take

| Step | Status | Blocking precondition |
|---|---|---|
| Resolve the 436/446 offset from upstream metadata | **DONE** (§2) | — |
| Choose frame floor E | **NOT DONE — PROPOSED** | owner decision; proposal is ≥ 3 primary / ≥ 6 sensitivity (`G5_D14_DESIGN_AMENDMENT.md` OD-D14-1/2) |
| Decide the `manyview_test_0` reserve | **NOT DONE — PROPOSED EXCLUSION** | owner decision; would mix CO3D protocols (OD-D14-3) |
| H-0 signature | **NOT DONE** | E chosen; D-14 amendment approved; owner |
| H-1 reserve by ID | **NOT DONE** | H-0; custodian named (R-04's institutional aspect is covered by the professor permission; the custody controls are H-1…H-4 themselves — see `G5_D14_DESIGN_AMENDMENT.md` §D.1) |
| H-2 near-duplicate audit against the 1,019 | **NOT DONE** | images acquired; frozen thresholds; `G5_NEAR_DUPLICATE_AUDIT_SPEC.md` |
| H-3 seal (content-addressed manifest, access ledger, labels with custodian) | **NOT DONE** | H-2; named custodian; `seal_holdout` authorization check |
| H-4 custody receipt | **NOT DONE** | H-3 |

The `confirmatory_holdout` path in `rhan_atlas/data/holdout.py` already refuses to seal or
open without an authorization record, a frozen preregistration hash and an unused token.
That refusal is the correct current behaviour, not a gap to work around.

## 8. Reproduction

| Check | Command | Result |
|---|---|---|
| Build and verify the artifact | `/tmp/rhan_f11_venv/bin/python scripts/build_g5_holdout_pool.py` | root `f6dd96af…4a8580`; pools 316 / 194 / 124 |
| Verify without rebuilding | `/tmp/rhan_f11_venv/bin/python scripts/build_g5_holdout_pool.py --check` | root verified |
| Focused tests | `/tmp/rhan_f11_venv/bin/python -m pytest tests/test_rhan_atlas_g5_holdout_pool.py -q` | **35 passed** |

The artifact records the SHA-256 of each input file, each upstream set-list member and its
archive, both content roots it consumed, the per-category lists for each tier, the full
reconciliation block, the frame-threshold table, and its own root. The root is recomputed
over everything except `generated_at_utc` and `root_sha256`.

## 9. Effect on the gates

None. G5 remains **NOT RUN**; G4 remains **FAIL**; U-01 remains **OPEN**; Wave 4 remains
**BLOCKED**; ADR-016 remains **PROPOSED**; nothing is frozen. No data was acquired, no label
was opened, no model was trained, and no holdout was constructed or sealed.
