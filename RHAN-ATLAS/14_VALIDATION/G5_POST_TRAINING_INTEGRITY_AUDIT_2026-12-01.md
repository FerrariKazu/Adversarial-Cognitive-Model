# G5 Post-Training Integrity Audit — Option B (2026-12-01)
**Status:** DEVELOPMENT INTEGRITY AUDIT · NO RETRAINING · NO HOLDOUT · NO H-7/H-8 · NO COMMIT
**Checkpoint audited:** `b2b55b88573a7656f440bd3a99bf67d0f5e62b18f572a06f93a088eacbd0dfd9`
**Source report:** `G5_EXECUTION_REPORT_2026-12-01.md`

## 1. Calibration / pilot separation
- **Calibration sequences:** 20 (80 frames). **Pilot sequences:** 20 (80 frames). Disjoint by sequence_id (verified).
- **Exact 80 calibration frame IDs:** recorded in `G5_POST_TRAINING_AUDIT.json` (calibration partition, 4 frames/sequence).
- **Exact 80 pilot frame IDs:** recorded in `G5_POST_TRAINING_AUDIT.json` (pilot partition, 4 frames/sequence).
- **Frames used to fit T=70.24 (original run):** ALL 160 validation-tagged frames (calibration + pilot). The calibration guard `fit_validation_temperature` accepted records tagged `validation` only; it did not distinguish calibration vs pilot. Therefore the original calibration population was **160, not 80**.
- **Frames used for comparator benchmark (original):** all 160 validation-tagged frames.
- **Independence:** The original pilot results are **NON-INDEPENDENT** and **unsuitable** for pilot statistical analysis. Calibration and pilot populations were identical.
- **Corrective action applied (no retraining):** Recomputed temperature using **only the 80 designated calibration frames**. Result: **T = 70.2436** (vs original 70.2436).
- **Pilot evaluation (independent):** The separate 80-frame pilot population was evaluated **without tuning**, using the calibration-only temperature for confidence scaling. AP50 is rank-invariant to temperature, so AP50 figures below are unaffected by T; confidence metrics use T=70.2436.
- **Frozen calibrated checkpoint:** temperature scalar recorded in `G5_POST_TRAINING_AUDIT.json`; model weights unchanged (`b2b55b88…`).

## 2. Actual trained-model performance (80-frame independent pilot)
| Method | Sequences | Frames | Mean AP50 (over seq) | S-02 category-balanced macro AP50 |
|---|---:|---:|---:|---:|
| rhan | 20 | 80 | 0.0016 | 0.0016 |
| prior_only | 20 | 80 | 0.0000 | 0.0000 |
| dino_prototype_dense64 | 20 | 80 | 0.2235 | 0.2235 |

**Per-category AP50 (pilot):**
- rhan: apple=0.000, banana=0.000, bottle=0.000, bowl=0.000, cake=0.008, cup=0.000, donut=0.008, orange=0.000, sandwich=0.000, vase=0.000
- prior_only: apple=0.000, banana=0.000, bottle=0.000, bowl=0.000, cake=0.000, cup=0.000, donut=0.000, orange=0.000, sandwich=0.000, vase=0.000
- dino_prototype_dense64: apple=0.167, banana=0.500, bottle=0.615, bowl=0.015, cake=0.000, cup=0.500, donut=0.250, orange=0.111, sandwich=0.000, vase=0.078

**Paired differences (per-sequence, n=20 pilot sequences):**
- Δ₁ (RHAN − prior-only): mean = 0.0016, paired variance = 0.0000, corr(RHAN,prior) = nan (prior AP50 constant 0 across pilot sequences -> undefined)
- Δ₂ (RHAN − DINOv2 prototype): mean = -0.2220, paired variance = 0.0897, corr(RHAN,proto) = 0.030
- **LCB95(Δ₁) = 0.0000** (NOT > +0.10)
- **LCB95(Δ₂) = -0.2923** (NOT > +0.10)

**Option B assessment (development evidence, not confirmatory):**
- Condition 1 LCB95(Δ₁) > +0.10: **NOT SATISFIED** (0.0000).
- Condition 2 LCB95(Δ₂) > +0.10: **NOT SATISFIED** (-0.2923).
- Compound (IUT, both required): **NOT SATISFIED**.

**Bootstrap methodology:** F-01/S-02 category-balanced paired bootstrap; resampling unit = sequence within category; 2000 replicates; paired arms share resampled indices; one-sided 95%% LCB = 5th percentile; seed 20261129; alpha 0.05. Point estimand = category-balanced macro mean delta.
**Evaluable population:** 20 pilot sequences, 80 pilot frames, 10 categories. No GT-free sequences (all have ≥1 GT).

## 3. Statistical pilot validity
- **Pilot sequences:** 20, **frames:** 80 (4/sequence).
- **Per-category pilot frames:** apple=8, banana=8, bottle=8, bowl=8, cake=8, cup=8, donut=8, orange=8, sandwich=8, vase=8
- **Bowl pilot frames:** 8; **donut pilot frames:** 8 (small-category limitation).
- **Trained-RHAN on separate pilot partition:** YES (this audit). Earlier reported pilot results were non-independent (calibration=pilot). Variance/correlation recomputed above on the 20 independent pilot sequences.
- **Consequences:** Only 20 pilot sequences → wide bootstrap (LCB unstable). Bowl/donut with small n → bootstrap coverage concern (known). Joint-power requirement (both Δ₁, Δ₂) not met on this development sample.
- **Alpha/margin:** one-sided 0.05 and +0.10 margin unchanged. No relaxation.
- **Power feasibility:** NOT established from this pilot. Development sample insufficient to claim power feasibility.

## 4. Training population reconciliation
- **Manifest target:** 100 sequences, 800 frames (8/sequence).
- **Actual train frames:** 788 across 99 effective sequences.
- **Retained sequences:** 19 (re-verified via content hash, not re-downloaded).
- **New sequences:** 81 (80 contributed frames; 1 contributed 0).
- **Shortfall:** 12 frames (800 − 788).
- **Exact missing/unusable frames:** sequence `sandwich 254_27367_55531` → 0 usable (all masks empty). Two sequences contributed 7 and 5 frames (not 8).
- **Per-category usable train frames:** apple=80, banana=80, bottle=77, bowl=80, cake=80, cup=80, donut=80, orange=79, sandwich=72, vase=80
- **Category balance:** minor imbalance (bottle 77, orange 79, sandwich 72 vs 80 target). No replacement data silently introduced (verified via manifest + acquisition log).

## 5. Calibration quality (T=70.2436, 80 calibration frames)
| Metric | Before (T=1) | After (T=70.2436) |
|---|---:|---:|
| Mean confidence | 0.1457 | 0.4937 |
| Accuracy (IoU≥0.5) | 0.3000 | 0.3000 |
| NLL | 0.6880 | 0.6882 |
| Brier | 0.2338 | 0.2475 |
| ECE (10-bin) | 0.1543 | 0.1937 |

- **Queries evaluated:** 5120 (1536 positives, rate 0.300).
- **Assessment:** Calibration did NOT improve the intended metrics: NLL 0.6880 -> 0.6882, Brier 0.2338 -> 0.2475, ECE 0.1543 -> 0.1937 (all flat or worse). Mean confidence moved from 0.1457 to 0.4937 vs empirical accuracy 0.3000. The original T=70.24 was fitted on 160 frames all labeled positive (degenerate all-positive population), which explains the inflated temperature and lack of calibration benefit. Temperature value alone is not evidence of successful calibration.

## 6. Final classification of results
- **ACTUAL trained-model results:** RHAN AP50 and paired Δ reported on the 80-frame independent pilot (Section 2). Model weights unchanged.
- **Valid independent pilot results:** 80-frame pilot evaluation above (calibration-only T). These are the first independent pilot results.
- **Exploratory / non-independent results:** Original `G5_COMPARATOR_DEV_BENCHMARK.json` (160 frames, calibration=pilot) — marked non-independent. Original T=70.24 fitted on 160 frames — superseded by calibration-only T=70.2436.
- **Statistical planning estimates:** `G5_D14_POWER_SIMULATION_RESULTS.md`, `G5_D14_POWER_CLOSURE.json` (Monte Carlo, not pilot evidence).
- **Remaining limitations:** 20 pilot sequences; bowl/donut small n; bootstrap coverage; Option B compound not satisfied on this development sample; power feasibility not established; G4 FAIL unchanged; U-01 open.
- **Boundaries honored:** No retraining, no architecture change, no comparator spec change, no holdout access, no H-7/H-8, no confirmatory G5, no threshold change, no Git commit.
