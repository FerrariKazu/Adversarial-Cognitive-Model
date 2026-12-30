# G12 — Compositional generalization and relational transfer

**Status: DRAFT 0.1 (2026-12-23). Nothing here is frozen.** No numeric threshold appears on purpose: thresholds come from a pilot on baselines and are frozen, with their origin recorded, before any sealed look. Everything measured before the freeze is labelled dev-derived/exploratory and `counts_as_evidence = False`.

## 1. The question

Does RHAN develop object-level representations that let it handle combinations of familiar concepts it never saw together, better than simpler systems given the same inputs and the same downstream budget?

What a PASS would show: on held-out compositions, at a fixed observation budget, RHAN beats the best baseline by a margin fixed in advance. What it would not show: real-world intelligence, learning from experience, or anything about concept acquisition (that is C3, section 8).

## 2. Hypotheses (each can fail)

- **H12-1:** RHAN's object-centric path generalizes to unseen compositions better than a dense-feature baseline with the same head size and training budget. External support: the ICML 2026 paper *Are Object-Centric Representations Better at Compositional Generalization?* (Kapl et al.) reports object-centric advantages on harder compositional splits under data or compute limits. That is their result on their benchmark, not ours; it is a starting point, not evidence for RHAN.
- **H12-2:** recurrent evidence integration adds measurable value at a fixed observation budget (ablation: RHAN with a single pooled pass).
- **H12-3:** object identity stays consistent across views (needed for any relation claim).

## 3. Data and splits

Dataset decisions (draft; terms must be read before any real-derived artifact is shared, as with CO3D B-004):

| Dataset | Role | Notes |
|---|---|---|
| **Super-CLEVR** | primary controlled compositional reasoning | 30,000 images, ten question-answer pairs per image; benchmark studies visual complexity, concept distribution, question redundancy and concept compositionality; single-image, so observation budget = 1 |
| **MOVi-C** | principal multi-view evaluation environment | multi-object video sequences with identities, attributes, positions and segmentation; C, D, E variants include held-out objects and backgrounds |
| **CLEVRTex** | reserved for a later robustness experiment | textured synthetic scenes; not introduced simultaneously with the first implementation; adapter reserved, not built |

Attributes: colour, shape, material, size. Relations: as the data supports them (left-of, above, inside, supports, larger-than). The initial local adapters for Super-CLEVR and MOVi-C are in `rhan/compositional/adapters.py` and read a normalized local scene-graph export; they never download data and never touch the network. All three datasets are recorded as unreviewed in `UploadPolicy`, so derived uploads stay withheld.

Splits are by combination, then by scene:

1. `train`: scenes built only from allowed combinations.
2. `dev-in`: new scenes, allowed combinations.
3. `dev-comp-easy` / `dev-comp-hard`: held-out combinations (hard = more attributes jointly new, as in Kapl et al.). In the fixture harness, easy has exactly one held-out combination in the scene and hard has two or more.
4. `dev-instance`: held-out object instances (unseen objects, familiar concepts).
5. `dev-comp-rel`: scenes whose objects are all familiar but whose relational composition (subject combination, predicate, object combination) is held out of every other partition.
6. `sealed test`: the same five kinds (`sealed-in`, `sealed-comp-easy`, `sealed-comp-hard`, `sealed-comp-rel`, `sealed-instance`). Its scene ids are **reserved up front** by hashing, at the time the plan is built, together with the held-out combination and relation lists; they are hashed (`sealed_hash`), never loaded by the development harness (`assert_sealed_untouched`), and opened once after the freeze.

Split-builder guarantees (all executed by `validate_split_plan`, none assumed):

- groups (whole sequences, `group_id` / `sequence_id`) are assigned to one partition by their strictest category, computed on the union of what the group contains;
- difficulty is not confounded with scene size: with `match_size=True` surplus easy groups are dropped into a recorded `unused` list, and the validator rejects a plan whose easy and hard splits differ by more than 0.5 mean objects;
- held-out combinations and held-out relation compositions may not occur in train, dev-in, dev-instance or the sealed familiar partitions;
- bootstrap clusters are groups, not scenes.

Leakage rules:

- split by group (sequence) before anything else; **all observations belonging to one scene/sequence stay in one partition** (never one frame in training and another from the same sequence in the sealed test);
- a held-out combination may not appear in any training scene, including as a background object;
- the combination list is part of the frozen spec and is hashed;
- image-disjoint is necessary, not proof of independence.

Stages:

- **A1** harness mechanics on a generated fixture (no scientific claim) — implemented in `rhan/compositional/` and `scripts/g12_harness.py`.
- **A2** single-view pilot on Super-CLEVR (and later CLEVRTex), after reading each dataset's terms.
- **A3** multi-view scenes with ground truth (needed for observation-budget and active-view claims; MOVi-C is the principal environment; CLEVRTex and Super-CLEVR are single-image, so budget = 1 there).
- **B** real transfer on CO3D, after A.

## 4. Tasks and measurements

| Capability | Measurement |
|---|---|
| Object identity | identity consistency across views (A3) |
| Object representation | localisation + attribute accuracy per object |
| Relational understanding | relation prediction accuracy |
| Compositional generalization | accuracy on held-out compositions |
| Uncertainty | calibration and selective risk on held-out compositions |
| Sample efficiency | accuracy versus training scenes |
| Evidence acquisition | accuracy versus observation budget |

Queries are answered by **programmatic composition over predicted relations** (for example, "what supports the object inside C?"), never by a language-model judge. The relation head operates on learned object-centric representations, not on ground-truth scene graphs: ground truth may supervise training and evaluation but must not leak into the inference features. The contact check in the harness verifies that features do not change when ground-truth relations are changed.

### 4.1 Relation head (work package 12c)

A small pairwise relation head takes object features and predicts predicates for ordered pairs (for example A above B, B inside C, A larger than B, A left of B, B supports A). It supports compositional queries by intersection over predicted relations; it does not accept a ground-truth scene graph as input. It is opt-in and off by default in the pipeline. Current code: `rhan/compositional/relation_head.py`.

### 4.2 Baselines (work package 12d)

Identical inputs, equal trained head size and equal training budget:

- **B0 trivial:** attribute-prior and majority.
- **B1 frozen DINOv2 dense features + small head.**
- **B2 conventional multi-view (pool across views).**
- **B3 alternative object-centric method on the same frozen features.**
- **B4 RHAN without recurrent evidence integration (single pooled pass).**
- An oracle using ground-truth object masks is allowed as an upper-bound diagnostic, not as an ordinary competitive baseline.

The fixture stand-ins in `rhan/compositional/baselines.py` use one identical `SmallHead` for every learned baseline; they are mechanics-only and not a claim about real DINOv2 or slot methods. Current code: `rhan/compositional/baselines.py`.

## 5. Primary outcome and decision rule

Primary: accuracy on `dev-comp-hard` (then sealed `comp-hard`) at a fixed observation budget, paired against the best baseline, cluster bootstrap over scenes, 95% interval. Verdict on the conservative bound: **PASS** only if the lower bound clears the frozen margin; **FAIL** if the upper bound is below it; otherwise **INCONCLUSIVE**. All other rows of section 4 are report-only.

The gate template `G12` is registered in `rhan/evaluation/gates.py` with `threshold = None` and no sealed-test evaluator wired. Its criterion is `comp_hard_accuracy_gain_vs_best_baseline` (`>=`), and its invariants are `scene_splits_disjoint`, `held_out_combinations_absent_from_train`, `relation_head_uses_learned_representations`, `queries_use_predicted_relations_only`. A fixture harness report is scope `smoke` with `counts_as_evidence = False` and stays BLOCKED until a pilot threshold is frozen.

## 6. Pilot and freeze

The pilot measures baseline accuracy, run-to-run variance and the number of scene clusters needed. From it we fix: margin over the best baseline, minimum detectable effect, scene counts and seeds. The freeze file records the origin of each number, the combination list and its hash. After the freeze: no retuning on dev-comp; one sealed look. Until then, no number from the fixture or any pilot is evidence.

## 7. Not in G12 (later research, not gates yet)

C3: few-shot concept acquisition, retention across sessions, noticing that a stored concept is inadequate, learning from a surprising observation. These need a concept memory that does not exist. Treat as a research target after G12 dev results. The unfamiliar-object demonstration comes after G12 and must be built from established capabilities on development data, leaving the sealed evaluation untouched. Concept memory, few-shot acquisition, continual learning and redesigned novelty detection are the next research generation and should be informed by G12 results.

## 8. Work packages

| WP | Content | State |
|---|---|---|
| 12a | split builder, held-out combination list + hash, metrics, conservative verdict logic, report (mechanics only, fixture) | usable draft: `rhan/compositional/harness.py`, `splits.py` |
| 12b | dataset adapters for Super-CLEVR and MOVi-C after the terms are read | initial local adapters only (`rhan/compositional/adapters.py`); CLEVRTex reserved; terms unread |
| 12c | relation head with tests and an off-by-default switch | draft implemented (`rhan/compositional/relation_head.py`); not wired to the pipeline |
| 12d | baselines B0–B4 on identical inputs | fixture stand-ins implemented and matched by head size (`rhan/compositional/baselines.py`); real frozen-feature baselines not built |
| 12e | pilot run and variance report | not started; needs real data |
| 12f | threshold proposal and freeze file | not started; no number proposed |
| 12g | dev run, then A3 multi-view data | not started |
| 12h | sealed look, once | not started |
| — | tests | `tests/unit/test_g12_compositional.py` (12 tests on the fixture) |

## 9. Dependencies and risks

- G2 is inconclusive (gain 0.015 against 0.02). G12 stands on the object-centric path, so G2's larger confirmatory run comes first or runs alongside.
- The object-centric advantage may not appear with frozen DINOv2 and our slot head; then G12 fails honestly and that is a finding.
- Dataset terms for Super-CLEVR, MOVi-C and CLEVRTex are unread; derived artifacts stay withheld until reviewed.
- Multi-view scenes need a renderer or a prepared dataset; decided after A2.
- GPU paths are unrun (B-002); real training/evaluation requires the GPU/data validation gap to close.

## 10. Capability matrix (what exists, what is demonstrated, what is aspired)

| Area | Item | Implemented | Demonstrated (dev) |
|---|---|---|---|
| Visual | object discovery | yes (S2) | inconclusive (G2) |
| Visual | attributes, relations, composition | preprocess relations no; relation head draft | no |
| Temporal | belief revision | yes | G5 pass (dev) |
| Temporal | prediction | yes (S5, S6, S12) | G6 pass (dev) |
| Decision | view selection | yes | G7 fail/limitation |
| Decision | abstention | yes | G5 pass (dev) |
| Learning | concept acquisition, retention, transfer | no | no |

## 11. Implementation sequence

1. G12 evaluation harness.
2. Dataset adapters.
3. Relation head.
4. Baselines.
5. Development pilot.
6. Freeze the experimental protocol and thresholds.
7. Full development evaluation.
8. Multi-view evaluation.
9. Sealed evaluation once.

The pilot establishes that the task is learnable, labels are correct, splits are valid and sample size is adequate. It is not used to tune the architecture repeatedly until results look favourable. This milestone is the main research priority after the 2.x preview baseline is established; no V3 is announced at this stage.

## 12. Roadmap position

| Step | Work | Done when |
|---|---|---|
| 1 | 2.x research-preview candidate | candidate prepared locally; no upload (D-063) |
| 2 | close what can be closed: G1 threshold freeze, pre-sized confirmatory runs for G2 and G4, diagnostic for G9 before confirmation | verdicts with power stated |
| 3 | G7 and G11 documented limits | written decision (done in 2.x preview) |
| 4 | G12: 12a harness, 12b adapters, 12c relation head, 12d baselines, 12e pilot, 12f freeze | frozen spec |
| 5 | G12 dev run, then A3 multi-view, then sealed look | verdict |
| 6 | unfamiliar-object demonstration (observe, choose view, predict, contradict, explain; transfer needs step 7) | demo runs on real CO3D objects |
| 7 | C3 concept memory and few-shot acquisition; redesign novelty detection (root of G9/G11) | a pre-registered gate |
| 8 | industrial track: ingest Real-IAD, run the pipeline, report | gate report on industrial data (parallel, does not block G12) |

Decisions still needed from the owner: approval of the G1 threshold proposal (`docs/G1_THRESHOLD_SPEC.md`), approval of the stage plan A1–A3, and dataset terms reviews before any real G12 data run.

## Pilot changes to record before the freeze (2026-12-30, harness g12-toy-readout/7)
- Whole colour-shape pairs are held out or trained (`pair_materials`); rungs have 30, 16 and 12 combinations.
- Training adds single-object position questions; they are never scored.
- `dev-seen` is the part of `dev-in` whose combinations the rung trained on; the health check reads it.
- Health requires attribute and relation questions to beat the majority answer for both controls and every image arm run.
- Recipe sweep (control arm, rung-80, seeds 7-10, dev only): `baseline` relation accuracy 0.972-0.988; kept.
