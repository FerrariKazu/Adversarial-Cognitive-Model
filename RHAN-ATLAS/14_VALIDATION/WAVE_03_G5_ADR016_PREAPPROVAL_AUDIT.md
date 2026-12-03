# ADR-016 Pre-Approval Consistency Audit (Updated)

**Status:** AUDIT ONLY — ADR-016 remains **PROPOSED** · **Date:** 2026-11-27
**Update:** Re-audited after resolution of I-1…I-6 in ADR-016 and freshness corrections.
No ADR-016 status change, no approval, no threshold change, no data acquisition,
no training, no holdout opened, no Wave 4.
**Audited artifact:** `16_ARCHITECTURE_DECISIONS/ADR_016_G5_SCOPE_RECONCILIATION.md`
**Predecessor:** `14_VALIDATION/WAVE_03_G5_SCOPE_RECONCILIATION.md`
**Authority basis:** archived v0.4 §24 (byte-verified); `g5-eval-v1`; C3 synthetic G6 ADR
**Constraints honored:** no model trained, no data acquired, no threshold changed, no gate
verdict changed, no Wave 4 started, no commit made. ADR-016 scope/content amended
for I-1…I-6 resolution; status remains PROPOSED (not approved).

---

## 1. Verification results (items 1–10)

| # | Check | Result |
|---|---|---|
| 1 | All 15 v0.4 §24 capabilities mapped to explicit gates or deferred paths | **PASS** — D-1 table has 15 rows matching v0.4 §24 names exactly; each has "Intended gate" and "In G5-v1?" columns; Generalization marked cross-cutting (partial). |
| 2 | Every normative reallocation has exact source citation and justification | **PASS** — D-1 table now has a "Source citation" column (I-3) citing v0.4 §24, reconciliation rows, closure proposal sections, `g5-eval-v1`, acceptance matrix, and C3 ADR per row. |
| 3 | Baseline-relative AP50 has explicit statistical design (comparator, margin, uncertainty, sample size, preregistration) | **PASS (with unresolved values)** — D-2a (I-1) specifies primary comparator (prior-only detector) with optional untrained negative control, exact comparator spec (checkpoint/algorithm, outputs, preprocessing, matching, eval config), metric/direction (AP50, superiority), margin (proposed +0.10, frozen only on approval, pilot-informable but frozen before confirmatory), paired bootstrap (1,000), sample-size discipline (ADR-014; pilot vs confirmatory), preregistration artifact + freeze. Margin and confirmatory sample size remain owner decisions (D-02, D-09), not invented. |
| 4 | ECE and Brier identify exact propositions, prediction heads, labels, evaluation population | **PASS** — D-0a (I-2) names objectness head/score, binary TP target (IoU ≥ 0.50 matching), matching protocol, FP inclusion, missed-detection exclusion (no conflation), duplicate/unmatched negatives, population fixed before evaluation, prior-only Brier baseline on the same population with prior estimated without test leakage, held-out population, sequence-level aggregation, and explicit non-extension. |
| 5 | Objectness never conflated with entity existence | **PASS** — D-6 now contains the verbatim non-conflation restatement (I-4) plus normative preservation in G5-v2/factor-compiler changes. |
| 6 | Untouched confirmatory evaluation requirement explicit with historical exposure verification | **PASS** — D-10 requires a newly constructed, sequence-disjoint, untouched population; names the exposed Stage 1B/1C partition (30 sequences, 185 frames) as exploratory-only; D-9 notes banana test-sequence exposure; "No previously exposed observation may be described as a fresh independent holdout." |
| 7 | Data authorization, annotation acquisition, training authorization remain separate | **PASS** — D-9 lists three independent conditions (manifest + authorization + training-approval supersession); reconciliation §4.2 distinguishes record vs permission. |
| 8 | No unsupported capability silently accepted or removed from 16 ambitions | **PASS** — color (D-4), visibility (D-5), existence (D-6), mask IoU (D-3), entity association (D-7), multiview geometry (D-8) all explicitly deferred or made conditional with documented justification; Consequences #6 retains all 16 ambitions (reconciliation §10). |
| 9 | G6-S / G6-R references consistent with C3 synthetic acceptance track | **PASS** — D-17a (I-5) maps deferred real-data capabilities to G6-R (blocked on G5) and restricts G6-S to synthetic inference machinery (C3 ADR §2). |
| 10 | Decision identifiers and approval list agree exactly | **PASS** — Header (D-01…D-15) now matches a "Decision identifier cross-reference" table mapping each owner decision to ADR-016 internal provisions (sub-identifiers) and listing internal-only provisions (I-6). |

## 2. PASS items

- 15/15 v0.4 §24 capabilities explicitly mapped (D-1), including the three specifically questioned items (entity association, multiview geometry, known-reference-posterior KL) with explicit gate assignment.
- Historical test-set exposure verified and recorded (Stage 1B/1C, banana); confirmatory holdout requirement explicit.
- Authorization/acquisition/training kept separate (D-9).
- No ambition dropped or marked complete; all 16 retained (reconciliation §10).
- U-01 remains OPEN; Wave 4 remains blocked; G5 remains NOT RUN.
- Mask IoU 0.40 vs 0.80 resolved as a documented gap (dropped from pass criteria; 0.80 not treated as normative) — consistent with unverified dossier status.
- Objectness/existence not conflated.
- G6-S/G6-R distinction exists in C3 ADR and is not contradicted by ADR-016.

## 3. Issue resolution status (post-update)

All six issues are now resolved in ADR-016 (status remains PROPOSED; values that
require owner approval remain flagged, not invented):

- **I-1 (item 3) — RESOLVED.** New subsection D-2a specifies comparator, metric/direction
  (AP50, superiority), margin (proposed +0.10, frozen on approval), sequence-level
  paired bootstrap (1,000), sample-size discipline (ADR-014; pilot vs confirmatory
distinguished), and preregistration artifact + freeze. Margin and confirmatory
  sample size remain unresolved owner decisions (D-02, D-09) and are not invented.
- **I-2 (item 4) — RESOLVED.** New subsection D-0a specifies detection-factor-only
  ECE/Brier: objectness head/score, binary TP target (IoU ≥ 0.50 matching),
  matching protocol, FP inclusion, missed-detection exclusion, held-out population,
  sequence-level aggregation, prior-only baseline, and explicit non-extension to
  category/color/visibility/existence.
- **I-3 (item 2) — RESOLVED.** D-1 table now has a "Source citation" column citing
  v0.4 §24, reconciliation rows, closure proposal sections, `g5-eval-v1`,
  acceptance matrix, and C3 ADR per row.
- **I-4 (item 5) — RESOLVED.** D-6 contains the verbatim non-conflation
  restatement and a normative preservation clause for G5-v2/factor-compiler changes.
- **I-5 (item 9) — RESOLVED.** New subsection D-17a maps deferred real-data
  capabilities to G6-R (blocked on G5) and restricts G6-S to synthetic inference
  machinery (C3 ADR §2).
- **I-6 (item 10) — RESOLVED.** New "Decision identifier cross-reference" section
  maps D-01…D-15 to ADR-016 internal provisions (sub-identifiers) and lists
  internal-only provisions; header approval reference (D-01…D-15) is now accurate.

Remaining values still requiring owner approval (not invented): margin M, confirmatory
sample size, and all D-01…D-15 decisions. ADR-016 remains PROPOSED.

## 4. Decisions requiring owner approval (from reconciliation D-01…D-15)

Unchanged from `WAVE_03_G5_SCOPE_RECONCILIATION.md` §11; ADR-016 does not supersede them:

- D-01 Banana admission (manifest + authorization + training-approval supersession)
- D-02 Detection gate: absolute AP50 ≥ 0.70 vs preregistered baseline-relative — **APPROVED by project owner 2026-11-27** (baseline-relative; M = +0.10 AP50 frozen on preregistration)
- D-03 Mask mean IoU — **APPROVED 2026-11-27** (drop from G5-v1 pass criteria; diagnostic only)
- D-04 Color — **APPROVED 2026-11-27** (keep unsupported in ontology v1)
- D-05 Real visibility — **APPROVED 2026-11-27** (keep synthetic-only)
- D-06 Existence/detection-probability model — **APPROVED 2026-11-27** (defer out of G5-v1)
- D-07 Entity association IDF1 — **APPROVED 2026-11-27** (defer to later gate)
- D-08 Multiview geometry — **APPROVED 2026-11-27** (conditional candidate only)
- D-09 Sample-size plan: adopt or replace Forge 1 pp estimate — **APPROVED by project owner 2026-11-27** (ADR-014 discipline adopted; inputs still missing)
- D-10 Head-training authorization: supersede Stage 1 "not authorized" gate
- D-11 uCO3D as future primary dataset (ADR needed)
- D-12 COCO/Argoverse 2 — **APPROVED 2026-11-27** (out of scope for G5-v1)
- D-13 Provenance of unregistered dossier — **APPROVED 2026-11-27** (remove citations; U-01 stays OPEN)
- D-14 Confirmatory holdout source: unused banana / upstream CO3D / uCO3D
- D-15 §3.1 mask-link justification — **APPROVED 2026-11-27** (preserve)

Plus ADR-016-internal items not in the above list that require approval if adopted:
- Continuous calibration implementation (C-09) and detection evaluator implementation (C-10) as prerequisites.
- Baseline-relative gate preregistration design (I-1).

## 5. Remaining external dependencies

- Amendments 1.2 and 1.3 (U-01 OPEN) — required before any source-authority closure; not provided.
- Banana manifest with content hashes and sequence-disjoint split — does not exist.
- Banana data-use authorization record — does not exist.
- Head-training authorization superseding Stage 1 gate — not recorded.
- Mask PNGs/archives for development sequences — not acquired (apple/bottle none locally; banana upstream only).
- Detection evaluator + AP50/IoU metric code — does not exist in repository.
- Continuous (Gaussian NLL/coverage) calibration code — categorical only (`UNCALIBRATED_CONTINUOUS`).
- Untouched, sequence-disjoint confirmatory holdout — not constructed.
- Forge power calculation / pilot for sample size — REPORTED/UNVERIFIED (ADR-014).
- Independent FL-RBPF exact reference (`rhan_atlas/verification/flrbpf_reference.py`) — IMPLEMENTED for T=1/T=2 small discrete cases (1000 T=1 + 200 T=2 cases run); G4 measured FAIL against proposed thresholds post-C1-C (T=1 per-detection KL median 0.00856, p95 0.08103, p99 0.14135; T=2 median 0.10893, p95 0.91316, p99 1.36632; T=1 full-assignment median 0.03739, T=2 0.23469; support failures T=1 1872 (143 above 1/N), T=2 396 (80 above 1/N)). The continuous (finite-horizon) exact reference is not built; G4 continuous quantities therefore remain NOT RUN/FAIL. Original pre-C1-C run: `g4_flrbpf_kl_report.json`; post-C1-C run: `g4_flrbpf_kl_report_after_c1c.json` + 8 raw batches; forensic diagnosis: `WAVE_02_C1_G4_FORENSIC_REPORT.md`.
- Storage budget for annotation archives (66–117 GB compressed) — not approved.

## 6. Can G5-v2 be written without changing frozen source or silently weakening requirements?

**Yes, conditionally.**

- Frozen source requirements that apply to G5 (v0.4 §24): AP50 ≥ 0.70 **or** a preregistered baseline-relative gate if the label set differs; ECE ≤ 0.05; Brier better than prior-only. These remain in G5-v2 unchanged. No frozen threshold is relaxed or removed.
- Deferred items (mask IoU, color, visibility, existence, entity association, multiview geometry, known-reference KL) were never frozen — they are PROPOSED/UNRESOLVED in `g5-eval-v1` §4 or belong to other gates (G4/G6/G7/G8). Removing them from G5-v2 pass criteria does not weaken a frozen requirement, provided they are recorded as **deferred with justification**, not dropped from the 16 ambitions (ADR-016 Consequences #6; reconciliation §10).
- The baseline-relative gate is explicitly permitted by v0.4 ("or a preregistered baseline-relative gate if the label set differs"). Adopting it is consistent with source, **not** a weakening, because the preregistration is now explicit in ADR-016 D-2a (I-1): comparator, margin, uncertainty, sample-size discipline, and freeze. G5-v2 must carry these unchanged.
- Required for G5-v2 to be non-weakening: (a) deferrals documented with justification and ambition retention; (b) baseline-relative gate fully preregistered (comparator, margin, uncertainty, sample size, freeze); (c) ECE/Brier scope named to detection factor + held-out population (I-2); (d) mask IoU retained as **descriptive diagnostic**, not pass criterion (D-3); (e) decision identifiers reconciled (I-6).

**Conclusion (updated):** All of I-1, I-2, I-3, I-4, I-5, I-6 are now resolved in
ADR-016 (see Section 3). G5-v2 is writable without touching the frozen
architectural source or weakening requirements, provided the remaining owner
approvals (D-01…D-15) and the unresolved numerical values (margin M, confirmatory
sample size) are frozen in the preregistration artifact before test access.
No frozen threshold was relaxed; deferred items remain recorded as deferred with
justification, not dropped from the 16 ambitions.

## 7. Guardrails (unchanged)

- G5 remains **NOT RUN**. No model trained, no calibration artifact fitted, no frozen threshold, no untouched holdout, no detection evaluator, no metric code.
- U-01 remains **OPEN**.
- Wave 4 remains **blocked** on G3 PASS, G4 PASS, G5 PASS.
- ADR-016 remains **PROPOSED**; no status change or decision modification made by this audit.
- No commit made. Manifest to be regenerated if this audit file is retained.