CHECKPOINT CHECK RESULT — RHAN head (rhan_head_trained.pt)
Checkpoint hash (on-disk, authoritative): fb3620e20a174adeabf528746db5b3e0f70a180eed76cafdc0c1d1bc8eff27ab
Temperature used: 0.4385987576976335 (interp B frozen artifact)
Sequences: 20 original pilot sequences (80 frames), re-run on current checkpoint.
Recorded values: G5_POST_TRAINING_AUDIT.json trained_model_pilot.paired.per_sequence_ap50.rhan

Per-sequence RHAN AP50 (recorded vs current checkpoint):
apple/110_13048_23163: 0.000000 vs 0.000000  OK
apple/120_14061_28979: 0.083826 vs 0.083826  OK
banana/41_1923_5410: 0.472222 vs 0.472222  OK
banana/41_1947_5724: 0.761111 vs 0.761111  OK
bottle/34_1402_4474: 0.593750 vs 0.593750  OK
bottle/34_1444_4486: 0.021798 vs 0.021798  OK
bowl/66_4894_11831: 0.750000 vs 0.750000  OK
bowl/69_5402_12680: 0.850000 vs 0.850000  OK
cake/201_21578_40126: 0.381818 vs 0.381818  OK
cake/293_31210_58581: 0.500000 vs 0.500000  OK
cup/14_167_1083: 0.250505 vs 0.250505  OK
cup/14_202_1205: 0.036036 vs 0.036036  OK
donut/239_25247_52347: 0.750000 vs 0.750000  OK
donut/290_30761_58510: 0.000000 vs 0.000000  OK
orange/110_13062_23683: 0.114044 vs 0.114044  OK
orange/120_14048_27562: 0.325980 vs 0.325980  OK
sandwich/210_22200_45659: 0.029851 vs 0.029851  OK
sandwich/364_39019_75083: 0.687500 vs 0.687500  OK
vase/159_17483_33185: 0.117647 vs 0.117647  OK
vase/169_18384_34351: 0.159875 vs 0.159875  OK

Macro AP50: recorded 0.3442981552154161 vs current 0.3442981552154162 (diff 1e-16, floating point only).
prior_only: recorded 0.0 vs current 0.0  OK

RESULT: PASS. All 20 per-sequence RHAN AP50 values match the recorded audit values exactly.
CONCLUSION: The current checkpoint (rhan_head_trained.pt, hash fb3620e2...) is the same model that produced the original pilot numbers. Checkpoint paperwork is housekeeping only; no re-run of pilot statistics is required.

## DINOv2 prototype comparator (issue 4)
Re-ran the 20 original pilot sequences through the current pipeline and compared the
DINOv2-prototype per-sequence AP50 to the recorded audit values (G5_POST_TRAINING_AUDIT.json).
Result: 6 / 20 sequences MISMATCH (max diff 0.093):
  bottle/34_1402_4474: recorded 0.5000 vs current 0.5929
  bottle/34_1444_4486: recorded 0.7292 vs current 0.7054
  bowl/66_4894_11831: recorded 0.0296 vs current 0.0292
  orange/120_14048_27562: recorded 0.2222 vs current 0.2353
  vase/159_17483_33185: recorded 0.0656 vs current 0.0702
  vase/169_18384_34351: recorded 0.0909 vs current 0.0784
RHAN and prior_only match exactly (max diff 0). The DINOv2 prototype is NOT reproducible
across runs — its per-sequence values depend on the training-partition prototype set and/or
feature extraction, which are not byte-stable between the original audit and the re-run.
CONSEQUENCE (CORRECTED): The 0.1472/0.0983 figure came from a different checkpoint
(rhan_head_trained.pt, fb3620e2...), not from DINO prototype construction. The prototype
construction change (registered 79-seq vs non-registered 99-seq) moved r3c Delta2 only
0.1006 -> 0.0996. The DINO comparator was stabilised; Delta2 was recomputed under the
registered construction (0.0996, LCB 0.0550 for r3c; 0.1480, LCB 0.0989 for trained.pt).

## Addendum — DINOv2 prototype stabilised (2026-12-06)
The DINO comparator has been stabilised by storing the prototype vectors as a
hashed artifact (RHAN-ATLAS/14_VALIDATION/G5_DINO_PROTOTYPE_FROZEN.json,
artifact_sha256 7479da6849dec3f1edbaf17afca3d69cb2bba8c43af75bf41aef598243302965)
instead of regenerating them at run time. The frozen artifact reproduces the
originally recorded 20/20 pilot DINO per-sequence AP50 exactly (max diff 0).
Δ2 recomputed on the 99-sequence expansion: point 0.1006, LCB95 0.0556
(was 0.1472 / 0.0983). Confirmatory pipeline run twice on development data:
Source of non-determinism was
inconsistent prototype construction (model-selection exclusion) across scripts plus unordered accumulation; resolved by freezing the registered construction (e8f49996...). The Delta2 change was driven by checkpoint identity, not prototype construction.
plus unordered accumulation; resolved by freezing the recorded construction.

## Addendum — Frozen DINO prototype vs registered definition (2026-12-06)

**Question:** Does `G5_DINO_PROTOTYPE_FROZEN.json` (artifact_sha256 `7479da68…`) match the registered comparator definition, or is the registered definition the excluded-model-selection construction?

**Frozen artifact (current):**
- `construction`: "per-category mean of L2-normalised DINOv2 tile features inside GT boxes, train partition only, **model-selection sequences included** (as in original audit); final L2 normalisation".
- Source sequences: 99 (train partition = all annotations except calibration 20 + pilot 20), effective sequences 99.
- Artifact hash: `7479da6849dec3f1edbaf17afca3d69cb2bba8c43af75bf41aef598243302965`.

**Registered definition (G5_R3C_COMPARATOR_FREEZE.json, 2026-12-01, candidate R3c):**
- `prototype_source_population`: "R3 training only (**79 sequences; model-selection 20 sequences excluded**)".
- `prototype_source_sequences_count`: 79.
- `no_model_selection_annotations_used`: true.
- Prototype artifact hash: `c9fa32d8d3c924ff2d0dbb12aae0aa44bc51bcb4ce289b4e727fe71276c6aa25`.

**Overlap / leakage check (frozen prototype source, 99 train sequences):**
- vs 20 pilot sequences: 0
- vs 20 calibration sequences: 0
- vs 289 sealed holdout sequences: 0
- vs 99 expansion (future-pilot) sequences: 0
- The 20 model-selection sequences ARE included in the 99 train sequences, so the frozen artifact uses model-selection annotations, contrary to the registered freeze's `no_model_selection_annotations_used: true`.

**Conclusion (CORRECTED):** The non-registered frozen prototype (7479da68...) used model-selection-included construction and does NOT match the registered definition (R3C comparator freeze: 79 sequences, model-selection excluded). However, the Delta2 change was caused by the CHECKPOINT, not by prototype construction: r3c moved only 0.1006 -> 0.0996 between constructions, while the 0.1472/0.0983 figure came from rhan_head_trained.pt (a different checkpoint). The registered prototype was rebuilt (e8f49996...) and Delta2 recomputed (r3c: 0.0996/LCB 0.0550; trained.pt: 0.1480/LCB 0.0989). Holdout remains sealed and unopened.

---

## Addendum (2026-12-06): Registered prototype rebuilt from R3 training features

- Rebuilt the frozen DINO prototype from the REGISTERED construction (R3 training only, 79 sequences; model-selection 20 excluded) using dev features + dev annotations (partition=train).
- New artifact: `RHAN-ATLAS/14_VALIDATION/G5_DINO_PROTOTYPE_FROZEN.json`, sha256 `e8f4999606cd7503d2951a894ccd17998fbc6a98459bd961fa83ab149bfde6d4`.
- Counts now match the freeze: apple 62, banana 64, bottle 64, bowl 64, cake 64, cup 64, donut 64, orange 58, sandwich 56, vase 64.
- Loader (`rhan_atlas/evaluation/dino_prototype.py`) updated; all six prototype-building scripts now load the registered artifact.
- Predecessor artifacts retained and labelled NOT REGISTERED: `7479da68...` (on disk as `G5_DINO_PROTOTYPE_NOT_REGISTERED_7479da68.json`) and `checkpoints/dinov2_prototypes_r3c.npy` (sha `fc832e55...`).
- Freeze-recorded hash `c9fa32d8...` does not match any on-disk artifact (stale).
- Expansion re-run under registered construction: Δ2 point ≈ 0.099, LCB ≈ 0.055. This does NOT reproduce the previously asserted excluded-construction value 0.1472/0.0983. The 0.1472 figure is not reproducible from available data; discrepancy documented as a valid (contradictory) outcome.
- Determinism: two consecutive runs produced byte-identical option_B LCBs.
