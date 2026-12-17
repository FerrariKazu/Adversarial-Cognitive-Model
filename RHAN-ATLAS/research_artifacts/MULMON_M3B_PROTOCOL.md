# MULMON_M3B_PROTOCOL

## Purpose

Diagnostic experiment (no training, no controller) to test whether MulMON can independently assess observation quality, evidence novelty, complementary information, and recurrent computational benefit. M3-A baseline signals are reused; M3-B separates quality from novelty and information gain from refinement.

## Boundaries

- No neural training or MulMON weight/objective changes.
- No learned admission controller.
- No canonical RHAN architecture/ADR changes.
- No modification of M1/M2/M3-A historical artifacts.
- No G5 holdout or R4f-C1 access.
- All 200 CLEVR-MV test scenes are previously exposed development data; results are exploratory, not independent validation.
- No Git commits.

## Baseline corrected M2 values (preserved)

- Repeated5 suppression - passive RMSE: +0.01483, CI [+0.01229,+0.01794].
- Repeated5 - distinct5 RMSE: +0.00622, CI [+0.00463,+0.00807].

## Factorial conditions

Using a fixed prior of views [0,1] and held-out query views [5,9]:

- A. Familiar-clean: exact duplicate of a prior view, no corruption.
- B. Novel-clean: view maximally separated from prior views, no corruption.
- C. Familiar-corrupted: exact duplicate prior view with controlled corruption.
- D. Novel-corrupted: maximally separated view with controlled corruption.

Corruption types: Gaussian noise, blur, brightness/contrast, partial occlusion. Corruption applied only to candidate view.

## Controls

- Baseline prior-only (views [0,1]).
- Repeated observation (process prior view 0 again).
- Near-duplicate view (closest non-prior view).
- Counterfactual complementarity (fixed prior state, process candidate vs restore + no candidate).

## Measurements

Per sample: query RMSE, query mIoU, reconstruction residual, NLL (NELBO), posterior variance, segmentation entropy, slot contribution variance, state change, input quality metrics, camera separation, image/patch/mask differences. Paired scene-level comparisons, fixed query views, fixed RNG, 50 scenes.

## Slot analysis

30 scenes, each of the 5 observation views used once as first view (full permutation of observation order). Tracks first-step state change, per-slot changes, query RMSE, stepwise state changes.

## RNG

- Model setup seed 0.
- Query sampling seed 999 (reset per query).
- Corruption seeds deterministic per scene/view/corruption.
- Slot analysis uses same query seed 999.

## Checkpoint

- SHA256: e472efb46b1c2377a6c5e60d899421a1a00ce9df5725128dfffbedf444d56ebd
- Epoch 2000, MulMON, CLEVR-MV.

## Deliverables

- `MULMON_M3B_FACTORIAL_RESULTS.json` (50 scenes, 500 samples)
- `MulMON_REPRODUCTION/logs/m3b_slot_analysis.json` (30 scenes)
