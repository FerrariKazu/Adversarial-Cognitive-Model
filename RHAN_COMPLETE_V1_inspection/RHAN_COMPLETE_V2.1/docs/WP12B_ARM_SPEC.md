# WP12b seven-arm specification (pre-pilot package)

**Status: DRAFT for owner review. Not frozen. Not evidence. No gate or threshold is changed.**
`docs/G12_SPEC.md` remains the DRAFT controlling specification; G12 stays **BLOCKED** and Step 3 is **NOT READY**.

This document specifies the seven arms in `rhan/compositional/baselines.py`, their inputs, supervision,
capacity, parameter accounting and scientific roles, and the candidate architectures added before the
pilot: the four-query `maskpool_pred` object-mask decoder (`rhan/compositional/mask_decoder.py`), the
train-only inductive `kmeans_128` baseline, and the complete nested experimentation manifest
(`rhan/compositional/manifest.py`).

## Shared protocol

- **Generated corpus and complete training manifest.** All scenes are generated toy scenes
  (`provenance: GENERATED`) from one seeded corpus. The split plan is built on that corpus, and the
  split-plan `train` split is the **complete training corpus**. No separately generated or external
  rung-training scenes exist, and no generated scene lies outside the manifest. On the default seed-7
  configuration (`n_eval_groups=50`, `views_per_scene=2`): 100 scene records = 20 training
  (10 base groups) + 4 `dev-in` + 14 `dev-comp-easy` + 14 `dev-comp-hard` + 10 `dev-comp-rel` +
  12 `dev-instance` + 0 `unused` + 26 opaque `toy_reserved_holdout` IDs.
- **Nested 80/40/20 ladder.** Rungs are deterministic nested subsets of **training base groups** ordered
  by `SHA-256(seed:group)`; the group count is rounded to the nearest integer (at least one group). The
  percentage unit is **training base groups**, not scenes, views, questions or combinations. On the
  default configuration: `rung-80` = 8 groups / 16 scenes / 64 questions, `rung-40` = 4 groups / 8 scenes /
  32 questions, `rung-20` = 2 groups / 4 scenes / 16 questions. The full training split has 10 groups /
  20 scenes / 80 questions. The old flat "64 questions per rung" configuration is reconciled as the
  80% rung; the lower rungs scale down deterministically.
- **Shared development evaluation.** Every rung evaluates on the same development scenes and the same
  questions (all five `dev-*` splits). Categories: `dev-in` in-distribution; `dev-comp-easy` and
  `dev-comp-hard` composition-held-out (one vs at least two held-out attribute combinations);
  `dev-comp-rel` relation-held-out; `dev-instance` instance-held-out. The manifest records explicit
  scene, group, view, per-object-instance and question identities (`question_id = scene_id:qNNNN`,
  `view_identity = scene_id:view_id`, provenance `GENERATED`) and validates coverage and nesting.
- **Reserved partition naming.** The synthetic reserved partition is reported and documented as
  `toy_reserved_holdout` (internal `SplitPlan.sealed` fields remain for compatibility). Its hash
  and isolation checks are preserved; the manifest contains only its IDs and hash (`contents_inspected:
  false`), and its contents are never extracted, trained on or evaluated.
- **Optimisation.** Adam, learning rate 0.01, 30 full-batch steps, BCE-with-logits loss, one model per
  arm/head-size/rung. Initialisation seed depends on seed, rung and head size only. No early stopping or
  evaluation-based model selection.
- **Common downstream relation head.** All feature arms feed the same head family and input dimension
  `patch_dim + q_dim` (`small` = one linear layer; `large` = one ReLU hidden layer with 128 units then
  linear). `prior_only` uses the same head family with input `q_dim`. Parameter counts below are
  computed numerically by `arm_parameter_breakdown`; arms are **not** claimed globally
  parameter-matched.
- **DINOv2 width.** `patch_dim=768`, `q_dim=18`, `n_objects=4`, `decoder_hidden=64`, `decoder_heads=4`.
  Frozen DINOv2 ViT-B/14 parameter count measured offline with `timm.create_model(..., pretrained=False,
  num_classes=0, img_size=224)` is **85,724,928** (dim 768, patch 14x14). The real DINOv2 checkpoint has
  **not** been executed in any local run; the sanity runs use the 64-wide `StubBackbone` fixed
  projection (49,152 frozen projection values; not a visual model and not trainable).
- **`maskpool_pred` supervision.** The four-query object-mask decoder is trained per rung on that rung's
  training-scene patch tokens and training-scene ground-truth masks using Hungarian matching plus
  BCE/Dice. The decoder is frozen before downstream relation-head training, and only the common relation
  head is optimised for QA. Evaluation inference takes patch tokens and question tokens only; predicted
  masks are scored against evaluation ground-truth masks **separately** from downstream relational
  accuracy. See the `maskpool_pred` section below.

## The seven arms

Parameter counts are trainable parameters (frozen backbone reported separately). Stub columns use
`patch_dim=64`, 16x16 patches on the default 96x96 sanity image (`P=36`, stub frozen projection
49,152); DINOv2 columns use `patch_dim=768` (`P=256`, frozen backbone 85,724,928).

| Arm | Inputs | Feature representation | Supervision | Trainable params small / large (stub-64) | Trainable params small / large (DINOv2) | Token capacity | Scientific role | Executable? |
|---|---|---|---|---|---|---|---|---|
| `oracle_attrs` | Ground-truth toy attributes/positions + question text | Analytic `answer_question` | None | 0 / 0 | 0 / 0 | Not applicable (0) | Consistency/upper-bound diagnostic only; dev-in 1.0 is expected by construction | Yes, diagnostic only |
| `prior_only` | 18-d question vector only | No image features | Train QA labels, BCE | 19 / 2,561 | 19 / 2,561 | 1 (question vector) | Question-prior / shortcut lower bound; not capacity matched | Yes |
| `dense_xattn` | All frozen patch tokens + question vector | Question projection query; one 4-head cross-attention read-out; concat question | Train QA labels, BCE | 17,939 / 28,609 (repr 17,856; head 83 / 10,753) | 2,377,747 / 2,477,825 (repr 2,376,960; head 787 / 100,865) | All patch tokens `P` (36 stub / 256 DINOv2) | Dense read-out reference; high-capacity, not token matched | Yes |
| `dense_reduced` | All frozen patch tokens + question vector | 4 learned question-conditioned queries compress patches to 4 tokens; mean; concat question | Train QA labels, BCE | 18,195 / 28,865 (repr 18,112; head 83 / 10,753) | 2,380,819 / 2,480,897 (repr 2,380,032; head 787 / 100,865) | 4 (= `n_objects`) | Dense compression baseline; head- and token-matched to `maskpool_gt`, **not** parameter-matched to it | Yes |
| `kmeans_128` | Frozen patch tokens + question vector | **Inductive:** codebook fitted from rung training-scene patch tokens only, frozen before dev evaluation; dev patch features assigned to nearest frozen centroids; mean assigned representation; concat question | Codebook unsupervised and train-only; head trained only on QA labels | 83 / 10,753 (repr 0; head 83 / 10,753) | 787 / 100,865 (repr 0; head 787 / 100,865) | min(K=128, available training tokens); 128 on DINOv2 and default stub corpus | Primary mask-free inductive grouping baseline | Yes |
| `maskpool_gt` | Frozen patch tokens + ground-truth toy object masks + question vector | Mean of 4 ground-truth mask-pooled object vectors; concat question | Head trained on QA labels; GT masks used as features at evaluation (oracle) | 83 / 10,753 (repr 0; head 83 / 10,753) | 787 / 100,865 (repr 0; head 787 / 100,865) | 4 (= `n_objects`) | Oracle-mask ablation / upper bound only; never a production path | Yes, oracle ablation only |
| `maskpool_pred` | Frozen patch tokens + four predicted object masks + question vector | Four-query `ObjectMaskDecoder` predicts 4 masks; invalid (empty/duplicate/low-coverage/low-confidence) masks are flagged and excluded; valid masks pool frozen patch tokens; explicit global-mean fallback if none valid; concat question | Decoder trained on **training-scene** GT masks only (Hungarian BCE+Dice), then frozen; common head trained on QA labels | 25,560 / 36,230 (repr 25,477 = decoder; head 83 / 10,753; head-only optimised 83 / 10,753) | 2,468,440 / 2,568,518 (repr 2,467,653 = decoder; head 787 / 100,865; head-only optimised 787 / 100,865) | 4 predicted object queries | Primary predicted-mask object-centric arm, isolated G12 component | Yes |

Additional diagnostic (not one of the seven primary arms and excluded from primary inductive
comparisons): **`kmeans_128_transductive`** performs per-scene k-means over each scene's own patch
tokens (including development scenes) and averages the resulting centres. Its head has the same
common-head counts as the inductive variant (83 / 10,753 stub; 787 / 100,865 DINOv2), but it is
reported only under `diagnostics["kmeans_128_transductive"]` with `primary_comparison: false`.

## Parameter accounting and unavoidable differences

The previous discrepancy between reported `dense_reduced` and `maskpool_gt` counts was a mismatch
between **total trainable parameters** and **head parameters** (or an unstated omission of the
representation module). Numerical accounting now separates frozen backbone, representation, downstream
head and total trainable parameters, and token capacity (`rhan/compositional/baselines.py`,
`arm_parameter_breakdown`):

- Common downstream head (input `patch_dim + q_dim`): explicit counts for both head sizes and both
  widths above. Across the five feature arms the head is identical (`83/10,753` stub, `787/100,865`
  DINOv2); `prior_only` (`19/2,561`) and `oracle_attrs` (`0`) are explicitly different.
- `dense_reduced` vs `maskpool_gt`: both use 4 tokens and the identical common head, but
  `dense_reduced` has trainable representation parameters (4 learned queries, question projection and
  cross-attention: **18,112** stub / **2,380,032** DINOv2) while `maskpool_gt` uses fixed ground-truth
  mask pooling (representation **0**). Their totals therefore differ by exactly those representation
  counts. They are capacity-matched and head-matched, **not** parameter-matched.
- `maskpool_pred` includes the decoder representation parameters (25,477 stub / 2,467,653 DINOv2) in
  addition to the same common head. Only the head is optimised after the decoder is trained and frozen.
- `dense_xattn` uses all patch tokens and has its own representation count; `kmeans_128` has no
  trainable representation; `prior_only` has no image path; `oracle_attrs` has no parameters.
- Frozen backbone counts (85,724,928 for DINOv2 ViT-B/14; 49,152 fixed projection values for the stub
  sanity placeholder) are reported separately and are never counted as trainable. No arm is described
  as parameter-matched to another beyond the explicitly stated head/token matches.

## Implemented `maskpool_pred` component

`rhan/compositional/mask_decoder.py` (isolated G12 experiment; not imported by RHAN's production
pipeline):

- `ObjectMaskDecoder`: four learned object queries attend to normalized frozen patch tokens through
  4-head cross-attention plus a residual projection; normalized queries and patch tokens produce four
  per-patch mask logits (logit scale and per-query bias).
- `hungarian_match_masks`: Hungarian assignment maximizing mask IoU between predicted and
  ground-truth masks.
- `mask_bce_dice_loss`: Hungarian-matched BCE + Dice over matched pairs, with unmatched prediction
  queries pushed toward all-zero targets; empty ground-truth sets are handled explicitly.
- `decode_predicted_masks`: flags `empty`, `duplicate_of`, `low_coverage`, `low_confidence` and
  `low_quality`; exposes `valid_indices` and `fallback_required`.
- `pool_predicted_objects`: pools frozen patch tokens with each valid predicted mask; invalid slots are
  zeroed; if no query is valid it uses the explicit global patch mean fallback.
- `predict_object_masks`: inference-only patch-token to probability function; its signature has no
  ground-truth mask argument.
- `segmentation_quality_from_predictions`: scores predicted masks against masks after prediction and
  reports detection recall/precision at IoU 0.5, mean matched IoU, coverage/confidence and quality-flag
  counts. It is reported separately from downstream QA accuracy.
- `train_mask_decoder`: deterministic Adam training on provided training-scene patches and GT masks.

The sanity pilot trains one decoder per rung on rung-training scenes only, freezes it, loads its weights
into each head-size `maskpool_pred` arm, trains only the common head, and scores dev segmentation
quality per split independently.

## Inductive k-means verification

`fit_kmeans_codebook(tokens, n_clusters=128, seed=..., n_iter=8)` accepts only 2-D training token
arrays and never receives development scenes. `_fit_inductive_codebook` in `toy_pilot.py` reads only
the rung's training scene IDs; `assign_to_codebook(tokens, codebook)` is read-only with respect to the
codebook. Tests verify determinism, train-only fitting, codebook immutability after dev assignment,
and that changing development features cannot change the fitted codebook. The pilot records
`fit_scene_ids`, `n_fit_tokens`, `k_requested`, `k_effective`, `codebook_sha256` and checks fit-scene
IDs are disjoint from all development scene IDs.

## Owner DINOv2 Kaggle integration runner

`scripts/g12_dinov2_smoke.py` is preserved and remains the owner-executed integration smoke test.
`scripts/g12_dinov2_kaggle_runner.py` is the owner-facing equivalent runner:

- `--weights` is required and defaults to `None`; no checkpoint path is selected or defaulted.
- `--weights-sha256` is required and must be a 64-character SHA-256 matching the local
  `.safetensors` file.
- It validates fail-closed, records the expected/actual SHA-256 and the pinned revision
  `DINOV2_B14_REVISION = 4685c99dabffe5affac90bd99dbffd25801ae58d`, and invokes the preserved smoke
  script with offline environment defaults. It does not download weights or start the Kaggle pilot.
- `--print-command-only` prints the validated command and preflight metadata without executing.

Example owner command (after placing an approved local checkpoint in the Kaggle input):

```bash
python scripts/g12_dinov2_kaggle_runner.py \
  --weights /kaggle/input/<owner-dataset>/<approved>.safetensors \
  --weights-sha256 <owner-supplied-sha256> \
  --device cuda --image-size 224 --n-scenes 2 --out /kaggle/working/g12_dinov2_smoke.json
```

The owner supplies/approves the checkpoint and executes the smoke. No real DINOv2 weights were
downloaded or executed while producing this pre-pilot package.

## Test coverage added/updated for this package

- `tests/unit/test_g12_mask_decoder.py`: mask cardinality/matching, Hungarian BCE/Dice, empty/duplicate/
  low-quality handling, pooling fallback, evaluation GT isolation, four-query arm aux shape.
- `tests/unit/test_g12_manifest.py`: complete manifest, explicit identities/provenance, deterministic
  nested 80/40/20 ladder with percentage unit, reconciled 64-question rung, shared development
  questions, opaque `toy_reserved_holdout`.
- `tests/unit/test_g12_arms.py`: seven primary arms, diagnostic separation, inductive codebook train-only
  behavior, common relation head, numerical parameter accounting, capacity matching.
- `tests/unit/test_g12_toy_pilot.py`: manifest/rung/nested checks, train-only codebook helper, maskpool_pred
  collation without evaluation GT, reproducible sanity payload, no ledger imports.
- `tests/unit/test_g12_dinov2_runner.py`: owner checkpoint/SHA requirements, no default checkpoint path,
  no downloader flag in the runner.
