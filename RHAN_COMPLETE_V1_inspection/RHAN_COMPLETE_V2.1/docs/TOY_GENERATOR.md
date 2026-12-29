# RHAN toy image path (WP12b)

**Status: DRAFT implementation and sanity checks only.** Everything in this
document describes generated toy data and deterministic CPU checks. No
threshold is proposed or frozen, no real dataset was used, no sealed scientific
dataset was accessed, `toy_reserved_holdout` contents were not opened or
evaluated, and the G12 gate stays **BLOCKED**. Generated content is labelled
`GENERATED` and must never enter the evidence ledger or be reported as
`OBSERVED` evidence.

## Toy generator

`rhan/compositional/generator.py` is a small procedural scene generator written
from scratch for RHAN. It is not CLEVR, Super-CLEVR, Kubric or any other
benchmark and carries no external licence.

- Deterministic (seeded `random.Random` + PIL rendering), CPU-only.
- 2 to 6 objects per base scene, 6 colours, 4 shapes, matte or shiny material,
  and 2 sizes.
- Objects in one scene have distinct `(colour, shape)` descriptors so toy
  questions are unambiguous.
- Each base group renders one or more jittered views; all views share a
  `group_id` and stay in one split (group integrity).
- Outputs RGB image, per-object masks, attribute tables (including bounding
  boxes and centroids), 3D positions, and relations.
- `combination_ladder(seed, train_fractions=(0.8, 0.4, 0.2), holdout_fraction=0.2)`
  returns nested train-allowed combination sets that never intersect the shared
  held-out set, with per-rung and ladder hashes. The toy pilot uses the shared
  held-out combinations; the 80/40/20 data ladder is now defined over nested
  training base groups in the complete manifest.
- `write_toy_scenes` writes PNG images/masks and an adapter-compatible JSONL
  file with `image_path`, `mask_paths`, `view_id` and `provenance: GENERATED`.
  Relations are mapped to the adapter predicates (`front_of` -> `above`,
  `behind` -> `below`) so `rhan.compositional.adapters.load_scene_records` reads
  the output back.

### Toy task

`generate_questions` makes deterministic binary questions about objects that
are present in the scene: material attribute questions and relation questions
(`left_of`, `right_of`, `above`, `below`). `answer_question` computes the
analytic ground-truth answer. The question vocabulary has 18 content tokens
(6 colours, 4 shapes, 2 materials, 4 relations, 2 question types).

## Complete manifest and nested 80/40/20 ladder

`rhan/compositional/manifest.py` builds one deterministic manifest
(`toy-experiment-manifest/1`, `provenance: GENERATED`) from the generated
corpus and split plan:

- **Training corpus.** The split-plan `train` split is the complete training
  corpus (`source: split_plan_train_split`, `is_all_training_scenes: true`,
  `external_training_scenes: []`). No separately generated rung-training scenes
  exist and no generated scene lies outside the manifest.
- **Nested rungs.** Rungs are nested deterministic prefixes of training **base
  groups** ordered by `SHA-256(seed:group)`; group count is rounded to the
  nearest integer (at least one group). The percentage unit is explicitly
  `training base groups`. On the default seed-7 configuration: `rung-80` = 8
  groups / 16 scene records / 64 questions, `rung-40` = 4 groups / 8 scene
  records / 32 questions, `rung-20` = 2 groups / 4 scene records / 16 questions.
  The full training split has 10 groups / 20 scene records / 80 questions.
  The previous flat 64-questions-per-rung configuration is reconciled as the
  80% rung; lower rungs scale down deterministically.
- **Shared development.** All five development partitions and their questions
  are identical across every rung: `dev-in`, `dev-comp-easy`, `dev-comp-hard`,
  `dev-comp-rel`, `dev-instance`. Categories are explicitly labelled:
  composition-held-out = easy/hard, relation-held-out = `dev-comp-rel`,
  instance-held-out = `dev-instance`.
- **Explicit identities.** Scene IDs, group IDs, view identity
  (`scene_id:view_id`), object-instance identities (`scene_id:object_id` plus
  split instance IDs), and question identities (`scene_id:qNNNN` with
  scene/group/view/type/text/answer/provenance) are recorded. Every question
  carries `provenance: GENERATED`.
- **Reserved partition.** The synthetic reservation is named
  `toy_reserved_holdout` in the manifest and reporting. It contains only scene
  IDs, its preserved hash and `contents_inspected: false`; its contents are
  never extracted, trained on, scored or placed in the evidence ledger.
- **Validation.** `validate_toy_experiment_manifest` rebuilds and checks the
  manifest hash, complete scene accounting, plan-train identity, nested
  strict-subset rungs, shared development scenes/questions, percentage unit,
  provenance, unique question IDs, and `toy_reserved_holdout` opacity/hash.

## Frozen image features

`rhan/compositional/image_features.py` provides two backbones:

- `FrozenDinoV2Backbone` reuses the project's frozen timm DINOv2 ViT-B/14
  adapter in `rhan/encoders/adapters.py` (`timm/vit_base_patch14_dinov2.lvd142m`,
  pinned revision `4685c99dabffe5affac90bd99dbffd25801ae58d`). The encoder is
  never trained. Only the pinned 40-character revision is accepted. **Only an
  explicit local `.safetensors` checkpoint is accepted**; an empty path or a
  hub download is refused before any adapter is built, and remote-code loading
  is not used. The SHA-256 of the supplied checkpoint is enforced when given and
  recorded as `loaded_weights_sha256` after loading. Loading is lazy; the real
  DINOv2 path was **not executed** on real weights in the WP12b sanity run.
  The frozen ViT-B/14 parameter count measured offline from timm's architecture
  (`pretrained=False, num_classes=0, img_size=224`) is 85,724,928 (dim 768,
  patch 14x14); this is an architecture count, not a claim about loaded weights.
- `StubBackbone` is a fixed random linear projection of raw patches for CPU
  tests and sanity checks. It is not a visual model; its numbers are plumbing
  only. Its frozen projection has `3 * patch_size^2 * backbone_dim` values
  (49,152 for the default 64-wide, 16-patch configuration) and is not trainable.

Mask pooling weights patch tokens by the mean mask fraction in each patch cell.
The cell map is computed from the mask dimensions and the patch grid, not by
walking the original image with model-patch steps, so a 96x96 mask used with a
224x224 DINOv2 model covers all 16x16 patch cells correctly. `coverage` is the
effective number of fully covered patches (sum of cell mask fractions); masks
below `min_coverage` (default `0.5`) are flagged `low_coverage`.
`FeatureCache` keys include the image hash, backbone name, revision, resolution,
minimum coverage, mask hashes, and checkpoint SHA-256; entries serialize and
reload from `.npz` with `allow_pickle=False`.

### Owner-run DINOv2 integration smoke and Kaggle runner

`scripts/g12_dinov2_smoke.py` is preserved for the owner to run on a GPU with an
approved local checkpoint. It records the checkpoint SHA-256 and pinned model
revision, checks that the loaded encoder is in eval mode with no trainable
parameters, extracts actual ViT-B/14 patch tokens from generated 224x224 toy
scenes, performs mask pooling, reports feature dimensions and coverage, exercises
`FeatureCache` save/reload, and compares repeated extraction. It never downloads
weights. The real checkpoint has **not** been executed in this review; do not
claim real DINOv2 validation until the owner runs it.

`scripts/g12_dinov2_kaggle_runner.py` is the equivalent owner-facing runner. It
requires both `--weights` (no default path; owner supplies/approves the local
`.safetensors` file) and `--weights-sha256` (required 64-character digest that
must match the file), records the SHA-256 and pinned revision in its preflight
line, sets offline environment defaults, and invokes the preserved smoke script.
It contains no downloader or remote-code flag and never starts the Kaggle pilot
automatically. `--print-command-only` prints the validated command without
executing it.

```bash
# Direct preserved smoke script:
python scripts/g12_dinov2_smoke.py --weights /path/model.safetensors --weights-sha256 <sha256> --device cuda --out /tmp/g12_dinov2_smoke.json

# Owner-facing runner (validates checkpoint + SHA, records pinned revision):
python scripts/g12_dinov2_kaggle_runner.py --weights /kaggle/input/<owner-dataset>/<approved>.safetensors --weights-sha256 <sha256> --device cuda --image-size 224 --n-scenes 2 --out /kaggle/working/g12_dinov2_smoke.json
```

## Seven image-path arms

The definitive arm specification, updated numerical parameter accounting,
fairness caveats and the implemented `maskpool_pred` component are in
[WP12b arm specification](WP12B_ARM_SPEC.md). Summary:

- `oracle_attrs` and `maskpool_gt` are diagnostics/ablations only.
- `maskpool_pred` is implemented as an isolated four-query object-mask decoder
  under `rhan/compositional/mask_decoder.py`: four learned queries, Hungarian
  matching, BCE/Dice loss, explicit empty/duplicate/low-coverage/low-confidence
  flagging and fallback, trained on rung training-scene masks only, frozen before
  downstream head training, and never given evaluation ground-truth masks or
  labels. It is **not** integrated into RHAN production. Segmentation quality
  (recall/precision at IoU 0.5, mean matched IoU, mask quality flags) is reported
  separately from downstream QA accuracy.
- `kmeans_128` is now **inductive**: the codebook is fitted from training-scene
  patch tokens only, frozen before development evaluation, and development
  features are assigned to frozen centroids. The per-scene clustering variant
  remains as diagnostic `kmeans_128_transductive`, reported only under
  `diagnostics` and excluded from primary comparisons.
- All feature arms use the common downstream relation head; parameter accounting
  reports frozen backbone, representation, downstream head and total trainable
  parameters plus token capacity. `dense_reduced` vs `maskpool_gt` differ by the
  trainable representation module despite identical token budget and head
  parameters; arms are not claimed globally parameter-matched.

These are draft proposals for the toy pilot; they are not frozen G12 arms and
no arm can change a gate verdict.

## Reproducible configuration and sanity checks

`rhan/compositional/toy_pilot.py` defines `ToyPilotConfig` (seed, generated
group budget, views, objects, image/patch size, stub width, steps, ladder
fractions, held-out fraction, oracle minimum sanity acceptance floor, minimum
coverage, k-means cluster request, mask-decoder width/heads/steps/lr). The
payload records the configuration and its hash, source hashes, complete
experiment manifest and manifest hash, split/manifest hashes, held-out
identities, parameter accounting, diagnostics, per-rung results/segmentation
quality, and explicit scene accounting.

Run the local sanity check (development splits only; `toy_reserved_holdout`
stays opaque; no real DINOv2 weights):

```bash
python scripts/g12_pilot.py --seed 7 --out /tmp/g12_toy_sanity.json
PYTHONPATH=. python scripts/g12_harness.py --source toy --seed 7 --n-scenes 50 --steps 30 --out /tmp/g12_toy_sanity.json
```

Sanity checks executed by `run_toy_pilot` include: split-plan validation and all
development splits present, scene/group disjointness across plan splits,
held-out object combinations/relations/instances absent from training and the
appropriate familiar dev splits, manifest validity/completeness/identities,
nested rungs using only training scenes and sharing development
scenes/questions, `toy_reserved_holdout` hash unchanged and untouched (contents
never inspected/extracted), deterministic features, all seven arms accounted at
both head sizes, capacity match for `dense_reduced`/`maskpool_gt`,
`maskpool_pred` executable/four queries/evaluation-GT isolated, inductive
k-means fitted on training scenes only, transductive k-means excluded from
primary arms, complete parameter accounting, segmentation quality reported
separately, and the oracle minimum-accuracy floor on `dev-in`.

**Sanity-report numbers and corrections (default seed 7: `n_eval_groups=50`,
`views_per_scene=2`, 96x96 stub).** The generated corpus has 100 scene records:
20 training (10 base groups) + 54 development (4 `dev-in`, 14 `dev-comp-easy`,
14 `dev-comp-hard`, 10 `dev-comp-rel`, 12 `dev-instance`) + 0 unused + 26 opaque
`toy_reserved_holdout` IDs. Rungs: 16/8/4 scene records and 64/32/16 questions;
the complete training manifest has 20 scene records / 80 questions. The observed
oracle `dev-in` accuracy is 1.0 because its answers use the same analytic
function that generated the labels; that is an analytic upper bound, not a
learned result. `oracle_min_acceptance=0.6` is a minimum sanity floor, not a
ceiling. Exact per-partition groups, scenes/views, object instances, object
observations and question counts are in `scene_accounting` and
`experiment_manifest` in the JSON payload.

The output JSON always sets `counts_as_evidence = False`, `scope = sanity`,
`threshold = null` and `gate_status = BLOCKED`. Passing these checks is a
mechanics result only; it is not scientific validation and it is not the G12
pilot.

## Relation to the rest of G12

`docs/G12_SPEC.md` remains the DRAFT controlling specification. This work
package adds only toy infrastructure; dataset terms for Super-CLEVR, MOVi-C and
CLEVRTex remain unverified (see `docs/G12_SPEC.md` and adapters), no real data
was touched, and the Kaggle pilot (Step 3) is not started.
