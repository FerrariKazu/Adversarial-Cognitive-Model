# RHAN-ATLAS — R4e-B execution report

Generated: 2026-12-02T15:12:57.024164+00:00

Scope: new-data training and memory validation on freshly materialised CO3D
sequences. No R4b/R4d/R4e-A population is reused, and no earlier result is
upgraded to an independent claim.

## 1. Completed operations

- Data audit: 5,571 eligible sequences after the four exclusion sources;
  Option B target (200 sequences = 100 train + 50 model selection + 50 replication)  is supported; the binding category is donut with 158 eligible.
- Selection: 200 sequences, 8 evenly spaced frames each, deterministic
  `sha256('<seed>:<category>:<sequence_id>')` ordering, one global used set.
- Original 150-sequence manifest preserved; 50 additions computed from the
  per-category deficits.
- Acquisition: 1120 frames fetched over HTTP in the full run (the remaining frames were already present from the limit-5 verification runs); 1200 of 1200 verified by CRC32 and SHA-256, 1200 materialised, 0 failed.
- Replication partition untouched: 0 frames materialised and `sealed: True`.
- Content-level duplicate audit: 1050 within-category sequence pairs checked; 10 geometry-confirmed duplicates and 48 pHash-band pairs reviewed; the within-sequence control flagged 122 frame pairs, so the detector is working.
- Selection repair: status COMPLETE; substitutions:
  - removed `70_6023_13845` (bowl) -> added `69_5482_12843` (min pHash hamming 14, max ORB ratio 0.75).

- Training: 100 sequences / 800 frames, 12 epochs, seeds [20261203, 20261204, 20261205], device cuda, optimizer Adam lr 0.001, clip 1.0, batch 1.
- Every candidate checkpoint persisted with its SHA-256:
  - `B_no_canvas__seed20261203.pt` sha256 `5633542b570f23e5…` (643s, loss 1.0113 -> 0.7622)
  - `B_no_canvas__seed20261204.pt` sha256 `cc8bb04b334b8ae2…` (642s, loss 1.0166 -> 0.7693)
  - `B_no_canvas__seed20261205.pt` sha256 `5082bf7ca868e929…` (636s, loss 1.0085 -> 0.7641)
  - `C_residual_canvas__seed20261203.pt` sha256 `ac2f4866bc560de0…` (494s, loss 1.0802 -> 0.9688)
  - `C_residual_canvas__seed20261204.pt` sha256 `044b486677e1be04…` (501s, loss 1.0782 -> 0.9855)
  - `C_residual_canvas__seed20261205.pt` sha256 `4812200f5272d01f…` (482s, loss 1.0758 -> 0.9772)
  - `D_gated_canvas__seed20261203.pt` sha256 `7f017a597ab86469…` (495s, loss 0.9964 -> 0.7760)
  - `D_gated_canvas__seed20261204.pt` sha256 `2ff8b70733420772…` (500s, loss 0.9956 -> 0.7754)
  - `D_gated_canvas__seed20261205.pt` sha256 `a96addc4c3966bac…` (517s, loss 1.0007 -> 0.7825)

## 2. Model-selection evaluation (identical observations)

| arm | seed | cos 1 | cos 2 | cos 4 | MSE 1 | MSE 2 | MSE 4 | observed MSE 1 | observed MSE 4 | prev-obs MSE 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_direct_scatter | - | 0.4893 | 0.5055 | 0.5162 | 2.3755 | 2.2154 | 2.1429 | 2.3721 | 2.1595 | 2.1660 |
| B_no_canvas | 20261203 | 0.5687 | 0.5965 | 0.6090 | 1.9786 | 1.8814 | 1.8348 | 1.9594 | 1.8456 | 1.8533 |
| B_no_canvas | 20261204 | 0.5651 | 0.5960 | 0.6101 | 1.9905 | 1.8817 | 1.8292 | 1.9599 | 1.8380 | 1.8452 |
| B_no_canvas | 20261205 | 0.5647 | 0.5945 | 0.6088 | 1.9891 | 1.8839 | 1.8310 | 1.9470 | 1.8385 | 1.8446 |
| C_residual_canvas | 20261203 | 0.4795 | 0.4748 | 0.4680 | 2.2479 | 2.2602 | 2.2795 | 2.2697 | 2.2931 | 2.3009 |
| C_residual_canvas | 20261204 | 0.4280 | 0.4235 | 0.4198 | 2.3894 | 2.4022 | 2.4122 | 2.3975 | 2.4158 | 2.4209 |
| C_residual_canvas | 20261205 | 0.4649 | 0.4593 | 0.4517 | 2.2900 | 2.3055 | 2.3258 | 2.3183 | 2.3347 | 2.3430 |
| D_gated_canvas | 20261203 | 0.5668 | 0.5818 | 0.5875 | 1.9897 | 1.9404 | 1.9406 | 1.9966 | 1.9563 | 1.9616 |
| D_gated_canvas | 20261204 | 0.5658 | 0.5822 | 0.5888 | 1.9944 | 1.9386 | 1.9278 | 1.9944 | 1.9414 | 1.9468 |
| D_gated_canvas | 20261205 | 0.5627 | 0.5779 | 0.5841 | 2.0069 | 1.9555 | 1.9475 | 2.0144 | 1.9598 | 1.9662 |

## 3. Pre-registered selection outcome

- `C_residual_canvas`: C1 False, C2 False, C3 False, C4 False, C5 False; mean LCB95 of MSE(1)-MSE(4) = -0.0392; MSE4/MSE4(direct) = 1.092
- `D_gated_canvas`: C1 True, C2 False, C3 False, C4 True, C5 True; mean LCB95 of MSE(1)-MSE(4) = 0.0443; MSE4/MSE4(direct) = 0.905

**Failed operation:** no learned candidate demonstrated credible accumulation on the new model-selection data. Per the pre-registration this is reported as a failure and replication is not run.

## 4. Candidate freeze

- Status: `NO_CANDIDATE`.
- Reason: no learned candidate demonstrates credible accumulation on the new model-selection data; reported as a failure and replication is not run

## 5. Memory diagnostics (optimisation only, not evidence)

| arm | seeds | final loss | across-seed SD | update norm | state drift | gate mean |
|---|---|---:|---:|---:|---:|---:|
| B_no_canvas | 20261203, 20261204, 20261205 | 0.7652 | 0.003667584272609161 | - | - | - |
| C_residual_canvas | 20261203, 20261204, 20261205 | 0.9772 | 0.008356862722320592 | 32426.390106598137 | 168.39402318914162 | - |
| D_gated_canvas | 20261203, 20261204, 20261205 | 0.7780 | 0.003970050766624081 | 192.7932473856459 | 127.0054632872343 | 0.10300656406090436 |

These quantities describe optimisation, not accumulation. Accumulation is
decided only by the pre-registered criteria on the held-out
50-sequence model-selection partition.

## 7. Inherited contamination and limitations

- Same-object duplicates are present in the preserved original selection (10 geometry-confirmed pairs, 48 pHash-band pairs).
- `bowl` has 15 selected sequences but at most 9 effective independent objects (3 duplicate groups).
- These pairs involve original train and model-selection sequences and cannot be removed without breaking the preservation requirement, so they are reported as an inherited design defect rather than silently fixed.
- One contaminated *added* sequence was substituted from the deterministic pool; its replacement was verified to be pHash-clear against every selected sequence.
- The 50-sequence replication partition was audited for duplicates only at release; the pre-registered substitution rule applies before evaluation.
- `bowl` per-category claims in this design rest on fewer independent
  objects than the nominal 15 selected sequences; treat them as weaker.
- Criterion C3 ("preserves previously observed information") is degenerate at
  1 glimpse because the previous-glimpse mask is empty there, so the metric
  is undefined; the decisive, non-degenerate failure is C2 -- neither learned
  candidate's 4-glimpse whole-grid MSE beats the no-canvas decoder's (D: 1.939
  vs B: 1.831).
- Feature-reconstruction MSE/cosine are not detector AP50 evidence.
- The 200-sequence allocation was a balanced design, not proof of power; the
  attainable precision is reported with the replication results.

## 8. Boundaries honoured

- Detector unchanged; G5 margin/alpha untouched; holdout plaintext not
  accessed; H-7/H-8 not executed; confirmatory G5 not run; the canvas is not
  integrated into R3c; R4b/R4d reused data is not promoted to independent
  evidence; no Git commits.

## 9. Hypotheses versus findings

- **Hypothesis:** learned persistent memory accumulates complementary
  spatial evidence on new CO3D sequences.
- **Model-selection result (negative):** the criteria were not met; the hypothesis is not supported on the new data.
- **Independent replication:** not run; the partition stays sealed until a candidate passes model selection.

