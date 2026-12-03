# Wave 3 G5-v2 — External Dependency Blocker Register

**Status:** REGISTER ONLY — **G5 NOT RUN** · **Date:** 2026-11-27
**Companion:** `WAVE_03_G5_V2_EVALUATION.md` (`g5-eval-v2`)

A manifest does not establish permission. A frozen model does not turn an exposed
test partition into a fresh holdout. G5 remains NOT RUN.

## Blockers

| # | Blocker | Status | Required for | Owner decision |
|---|---|---|---|---|
| B-01 | Banana admission: manifest with content hashes + sequence-disjoint split | Does not exist | Multiview geometry candidate; box/mask supervision | D-01 (supervisor/institutional) |
| B-02 | Banana data-use authorization (non-commercial, storage, subset, no redistribution, budget) | Not recorded | Banana development sequences | D-01 |
| B-03 | Head-training authorization superseding Stage 1 "not authorized" gate | Not recorded | Any trained head | D-10 |
| B-04 | Annotation acquisition (mask PNGs/archives) for development sequences | Not acquired (apple/bottle none locally; banana upstream only) | Category/detection/box/mask supervision | Supervisor/institutional |
| B-05 | Confirmatory holdout source construction | Not constructed | Any confirmatory claim | D-14 |
| B-06 | Sample-size / power calculation (all ADR-014 inputs) | REPORTED/UNVERIFIED (Forge ≈1,300) | Confirmatory power | D-09 |
| B-07 | Supervisor/institutional approvals (D-01, D-10, D-11, D-14) | Pending | Data use, training, acquisition, holdout | D-01/D-10/D-11/D-14 |
| B-08 | Amendments 1.2/1.3 (U-01) | Missing | Source-authority closure | U-01 |
| B-09 | Storage budget for annotation archives (66–117 GB compressed) | Not approved | Strategy 2 acquisition | Supervisor/institutional |
| B-10 | Untouched, sequence-disjoint holdout | Not constructed | Confirmatory evaluation | D-14 |

## Exposed partition (not a fresh holdout)

The Stage 1B/1C test partition (30 sequences, 185 frames) is exposed by prior
evaluation (Stage 1B baseline comparison; Stage 1C final evaluation). It supports
exploratory/descriptive analysis only. It may not be used to freeze thresholds,
select models, or claim a pass. No previously exposed observation may be
described as a fresh independent holdout.

## Smallest valid fresh holdout sources (increasing cost)

1. Unused banana sequences (≈20 sequences, small, unverified; requires manifest + authorization).
2. Unused upstream CO3D sequences (moderate acquisition; bounded subset with fresh holdout split).
3. uCO3D (largest scope, best diversity; requires ADR for new dataset, ontology version, manifest, class vocabulary).

## Guardrails

- G5 remains NOT RUN.
- U-01 remains OPEN.
- Wave 4 remains blocked on G3 PASS, G4 PASS, G5 PASS.
- No commit made. No threshold changed. No model trained. No data acquired.