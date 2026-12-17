# G5 RHAN Failure Investigation — Option B (2026-12-01)

**Status:** FORENSIC INVESTIGATION · NO RETRAINING · NO ARCHITECTURE CHANGE · NO HOLDOUT ·
NO H-7/H-8 · NO COMMIT
**Checkpoint audited:** `b2b55b88573a7656f440bd3a99bf67d0f5e62b18f572a06f93a088eacbd0dfd9`
**Independent pilot results:** RHAN AP50 0.0016 · DINOv2 prototype 0.2235 · prior-only 0.0000 ·
LCB95(Δ₁)=0.0000 · LCB95(Δ₂)=−0.2923

---

## 1. Confirmed implementation defects

### 1.1 CRITICAL — `reset_parameters` zeroes all LayerNorm weights and biases

- **Location:** `rhan_atlas/training/detector.py`, `QueryDetectorHead.reset_parameters`.
- **Code:**
  ```python
  for parameter in self.parameters():
      if parameter.dim() >= 2:
          nn.init.xavier_uniform_(parameter, gain=1.0, generator=generator)
      else:
          nn.init.zeros_(parameter)
  ```
- **Defect:** `nn.LayerNorm.weight` and `.bias` are 1-D parameters, so they fall into the
  `else` branch and are initialized to **zero**. Standard PyTorch `LayerNorm` initializes
  weight=1, bias=0. By zeroing the gain, every LayerNorm computes
  `0 * normalized_input + 0 = 0`, regardless of input.
- **Evidence (checkpoint):** all 12 LayerNorm `weight` tensors are exactly 0.0 (mean 0, std 0);
  `norm3.bias` in layer 1 has tiny residual values from training, but weights remain 0.
- **Consequence:** the entire transformer body (self-attention, cross-attention, FFN) is dead.
  Decoded query features are ~0, so the shared `box` and `objectness` linear layers see
  only a constant input. The model cannot use image information or query identity.
- **Confirmed by in-memory diagnostic:** with LayerNorm gain corrected to 1 (all other
  parameters unchanged from the trained checkpoint's initialization scheme), a single
  forward pass on a training frame produces 64 **distinct** boxes and scores with std 0.809.
  With the defective init, all 64 boxes are byte-identical (0.4753, 0.4003, 0.4380, 0.3925)
  and scores are constant (0.1457).
- **Severity:** critical. This single defect explains the complete mode collapse.

### 1.2 LayerNorm bias zeroing (part of 1.1)

- Biases are also zeroed. Even if gains were corrected, biases at 0 are acceptable
  (standard init), but combined with zero gain the normalization is fully disabled.

### 1.3 Minor — parameter-count documentation discrepancy

- Module docstring / readiness report describe the head as "≈ 1 M parameters"; actual count
  is 504,837. Not a functional defect, but the report should be corrected.

---

## 2. Confirmed training defects

### 2.1 Mode collapse to the dataset-mean box

- **Evidence (diagnostic on 200 training frames):**
  - All 64 queries emit the **identical** box `(cx=0.4753, cy=0.4003, w=0.4380, h=0.3925)`
    on every frame (std = 0.0 across 12,800 query outputs).
  - Mean best IoU = 0.3568 (the mean box happens to overlap some GTs).
  - Recall@IoU0.5 = 0.15 (top-1 = top-5 = … = top-64, because all candidates identical).
  - Objectness score = 0.1457 for every query on every frame (std = 0.0).
  - Score–IoU Spearman correlation is undefined (scores constant) → no ranking signal.
- **Mechanism:** with the transformer dead (defect 1.1), only the final linear layers train.
  The shared `box` linear's bias converges to the marginal mean of the (cx,cy,w,h) targets
  across the training set; the `objectness` bias converges to the marginal positive rate
  (≈0.15). No image-conditioned or query-specific learning occurs.
- **Training loss progression (total only — components not recorded):**
  epoch 1 2.2080 → epoch 15 1.9672, plateauing after epoch 5. The 0.24 drop is consistent
  with learning the marginal mean box and base rate, not localization.

### 2.2 Per-epoch loss components not recorded

- `G5_RHAN_TRAINING_RESULTS.json` stores only `total` loss per epoch. `objectness`, `l1`,
  and `giou` are computed by `l_det` and returned, but the training script does not persist
  them. This prevents diagnosing which term drove learning. **Diagnostic gap, not a model
  defect.**

### 2.3 Sparse box supervision

- Each training frame has exactly 1 ground-truth box. `l_det` matches 1 of 64 queries per
  frame via Hungarian assignment; the other 63 receive only objectness negatives and no
  box gradient. With the transformer dead this is moot, but even after fixing 1.1, 1 match
  per frame is thin supervision for 64 queries. (Hypothesis — see §7.)

---

## 3. Confirmed evaluation / coordinate defects

**None found.** Coordinate and evaluator audit results:

- Image preprocessing (resize-518 bicubic, center crop, ImageNet norm) is consistent with
  the DINOv2 feature extraction and the comparator path.
- Feature grid: 37×37 DINOv2 patches pooled to 8×8 tiles via `tile_pool` using the same
  `_boxes()` grid as the comparators. Consistent.
- Query box parameterization: head outputs `(cx,cy,w,h)` via sigmoid → [0,1]; training
  targets converted from normalized `(x1,y1,x2,y2)` to `(cx,cy,w,h)` correctly.
- Evaluation conversion (cxcywh → xyxy) verified on synthetic fixtures; `Box` validation
  and IoU correct; AP50 perfect-match test returns 1.0.
- RHAN, prior-only, and DINOv2 prototype all emit 64 candidates per frame and are scored
  under identical matching, AP50, empty-frame, and candidate-accounting rules. No evaluator
  advantage or disadvantage.
- **Conclusion:** the 0.0016 pilot AP50 is a real model failure, not an evaluation artifact.

---

## 4. Localization-versus-ranking diagnosis

- **RHAN does not generate useful boxes.** It emits one constant mean box per frame.
  Best IoU among 64 queries = 0.357 (median 0.363); only 15% of frames reach IoU≥0.5.
  Because all 64 candidates are identical, top-k recall does not improve with k.
- **Ranking is degenerate:** objectness is constant (0.1457), so there is no ordering;
  score–IoU correlation is undefined.
- **DINOv2 prototype (for comparison):** mean best IoU 0.533, top-1 hit rate 0.55,
  generates genuinely image-dependent boxes via tile energy. RHAN is worse on both
  localization and ranking.
- **Verdict:** RHAN fails to generate useful boxes in the first place. Ranking is a
  non-issue because there is nothing to rank. Fixing defect 1.1 is prerequisite before
  any ranking analysis becomes meaningful.

---

## 5. Calibration findings

### 5.1 Reconciliation of the "all-positive" description vs 30% positive rate

Two different label populations were used, and the report conflated them:

1. **Frame-level calibration (original `g5_calibrate_rhan.py`):** one logit per frame =
   mean objectness over 64 queries; label = 1 for every frame (all frames contain an
   object). This is the "all-positive target population" (160 frames → 160 positives).
   Fitting a temperature on all-positive labels is degenerate: the optimizer inflates T
   to push confidences toward 1.0, yielding T ≈ 70.24.
2. **Per-query calibration (integrity audit):** 5,120 queries (80 frames × 64), label = 1
   if the query's predicted box has IoU ≥ 0.5 with the GT. Positive rate = 1,536/5,120
   = 0.300 (matches the reported 30%).

### 5.2 Why T ≈ 70.24

The frame-level all-positive objective minimizes BCE with all labels = 1. With
objectness logits centered near the base rate (~−1.77), the only way to make
sigmoid(logit/T) ≈ 1 for all samples is T → large. Hence T = 70.24.

### 5.3 Why NLL, Brier, ECE became worse

- Per-query temperature scaling with T = 70.24 raised mean confidence from 0.146 to
  0.494 against an empirical accuracy of 0.300 — moving confidence *away* from accuracy.
- NLL 0.6880 → 0.6882, Brier 0.2338 → 0.2475, ECE 0.1543 → 0.1937 (all flat or worse).
- Root cause: the temperature was fitted on a degenerate all-positive population, then
  applied to a per-query population with 30% positives. The objective mismatch guarantees
  miscalibration.

### 5.4 Calibration objective mismatch

- `fit_validation_temperature` accepts frame-level logits and binary labels but does not
  verify that labels reflect the intended query-level predictions. It also does not
  distinguish calibration vs pilot frames (partition tag only), which allowed the 160-frame
  conflation (see integrity audit §1).

### 5.5 Conclusion

- Temperature value alone is not evidence of successful calibration. The reported
  T = 70.24 is an artifact of degenerate fitting, not a useful calibration. **No new
  temperature should be fitted** until the detector itself is fixed and a proper
  per-query calibration population is defined.

---

## 6. Unresolved hypotheses

1. **Whether fixing LayerNorm init alone restores localization.** Strongly suggested by
   the in-memory diagnostic (diverse outputs appear immediately), but training dynamics
   (loss components, gradient flow, convergence) are unverified. Only a full retraining
   run can confirm.
2. **Whether 788 frames / 15 epochs / 64 queries is adequate** after the init fix.
   Unknown; the current run cannot answer this because the model never learned.
3. **Whether the Hungarian matching cost (L1 − 2·prob) is appropriate.** Not tested;
   standard DETR uses L1 + GIoU cost. Could affect matching quality but is secondary to
   the init defect.
4. **Whether query diversity will persist through training** after the fix. The
   self-attention may still collapse if not regularized (e.g., no query positional
   encoding, shared box head). Unknown.
5. **Whether the 8×8 tile feature grid (64 tokens) provides sufficient spatial resolution**
   for box regression. The prototype achieves 0.2235 AP50 on the same features, so the
   features carry localization signal; but the head's capacity to use them is untested
   (post-fix).

---

## 7. Severity-ranked potential causes

| Rank | Cause | Status | Severity |
|---:|---|---|---|
| 1 | LayerNorm weights/biases zeroed in `reset_parameters` | **Confirmed** | Critical |
| 2 | Mode collapse to dataset-mean box (consequence of #1) | **Confirmed** | Critical |
| 3 | Degenerate calibration (all-positive frame-level labels) | **Confirmed** | High |
| 4 | Calibration/evaluator population conflation (160 vs 80) | **Confirmed** | High |
| 5 | Loss components not recorded (diagnostic gap) | **Confirmed** | Medium |
| 6 | Sparse box supervision (1 GT/frame) | Hypothesis | Medium |
| 7 | Insufficient data/epochs | Hypothesis | Unknown |
| 8 | Hungarian cost formulation | Hypothesis | Low |
| 9 | Doc param-count discrepancy | Confirmed | Low |

---

## 8. Recommended corrective actions

1. **Fix `reset_parameters`** to initialize LayerNorm weights to 1.0 and biases to 0.0
   (standard PyTorch default), while keeping Xavier for ≥2D parameters and zeros for
   other 1D params (or, better, delegate to PyTorch defaults). This is a development-only
   implementation fix — no architecture change.
2. **Preserve the failed checkpoint** (`b2b55b88…`) and training results untouched
   (already done).
3. **Re-run training** with the corrected init on the same 788-frame population, same
   hyperparameters, new checkpoint hash. Record per-epoch `objectness`, `l1`, `giou`
   components. This requires authorization (not performed here).
4. **Fix calibration** to use per-query IoU-based labels (or a proper binary frame-level
   target with negatives) and to enforce calibration/pilot separation at the guard level.
5. **Fix the statistical record** flag (done: `independent_pilot_available` set to true
   with reconciliation note).
6. **Use `category_balanced_paired_bootstrap`** (already frozen) for all paired LCB
   computations, not uniform resampling.
7. **Add a regression test** asserting LayerNorm gains are non-zero after `reset_parameters`,
   and a smoke test that a forward pass on random input produces non-constant outputs.

---

## 9. Which corrections require architecture/objective changes

- **None of the confirmed defects require architecture or objective changes.**
  Defect 1.1 is a one-line initialization fix. Defect 3 (calibration) is a procedure fix.
- **Hypotheses (§6) may require objective changes** if, after the init fix, localization
  remains poor: e.g., query positional encodings, per-query box heads, or matching-cost
  adjustments. These are not authorized now.

## 10. Which corrections can be tested via development-only implementation fixes

- Fix 1 (LayerNorm init) + retraining on existing development data.
- Fix 4 (calibration procedure) on existing validation frames.
- Fix 5 (statistical flag) — already applied.
- Fix 6 (bootstrap function) — already applied in the integrity audit.
- Fix 7 (tests) — can be added without data.

## 11. Proposed next experimental protocol (protecting the consumed pilot)

1. **Do not reuse the 80-frame pilot** for any tuning, model selection, or hyperparameter
   choice. It is consumed diagnostic evidence.
2. If a fresh pilot is needed, carve a **new** 20-sequence pilot split from the
   development train pool (or acquire new sequences), keeping it sequence-disjoint from
   both training and the original pilot.
3. **Step A:** Fix LayerNorm init; retrain on the existing 788-frame train split; record
   full loss components. Evaluate on a **held-out-from-training** development subset
   (not the consumed pilot) for sanity.
4. **Step B:** Only after Step A shows non-collapsed, image-conditioned boxes, run the
   full development pilot on the **new** pilot split. Compute S-02 category-balanced
   macro AP50 and paired LCBs using the frozen bootstrap.
5. **Step C:** If Option B conditions are met on the new pilot, proceed toward H-7/H-8
   authorization. If not, iterate on hypotheses in §6 (still development-only).
6. **Throughout:** no holdout access, no threshold changes, no ADR-016 changes, no
   confirmatory G5.

---

## Boundaries honored

- No retraining performed. No architecture changed. No loss or thresholds changed.
- No ADR-016 modification. No pilot data used for tuning. No holdout access.
- No H-7/H-8 executed. No confirmatory G5. No Git commits.
- The consumed 80-frame pilot was used only for diagnostic evaluation (already completed
  in the integrity audit), not for tuning.
