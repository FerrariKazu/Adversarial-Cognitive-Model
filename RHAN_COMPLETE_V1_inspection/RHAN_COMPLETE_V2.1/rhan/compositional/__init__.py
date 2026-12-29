"""G12 compositional-generalization harness (DRAFT, fixture mechanics only).

This package adds the infrastructure for the G12 research question (see
``docs/G12_SPEC.md``): a synthetic fixture, a combination-disjoint split builder,
a small relation head over object-centric features, matched baselines B0-B4, and
initial local adapters for Super-CLEVR and MOVi-C.  It is OFF by default and is
not imported by the pipeline.  Everything here is exercised on a generated
fixture with scope ``smoke`` and ``counts_as_evidence = False``; no experiment
on real data has been run, no threshold is frozen and no dataset term has been
reviewed.
"""
from .adapters import (DATASET_TERMS, AdapterNotReady, SceneAdapterError, load_scene_records,  # noqa: F401
                       terms_status, validate_scene_records)
from .baselines import (ARM_NAMES, DIAGNOSTIC_ARM_NAMES, MajorityPrior, MaskPoolPredNotImplemented,  # noqa: F401
                        arm_names, arm_param_counts, arm_parameter_breakdown, assign_to_codebook,
                        baseline_names, build_arm, common_head_parameter_count, fit_kmeans_codebook,
                        kmeans_128_centers, per_scene_accuracy, predict_baseline, train_baseline)
from .fixture import (COLORS, MATERIALS, PREDICATES, SHAPES, SIZES, FixtureObject, FixtureRelation,  # noqa: F401
                      FixtureScene, all_attribute_triples, generate_fixture_scenes, scene_object_features)
from .generator import (TOY_COLORS, TOY_MATERIALS, TOY_SHAPES, TOY_SIZES, ToyObject, ToyScene,  # noqa: F401
                        answer_question, combination_ladder, encode_question, generate_questions,
                        generate_toy_scenes, question_vocab, write_toy_scenes)
from .image_features import (DINOV2_B14_REVISION, FeatureCache, FrozenDinoV2Backbone, ImageFeatureResult,  # noqa: F401
                             ObjectFeatures, StubBackbone, extract_batch, extract_image_features,
                             pool_mask_features)
from .manifest import (DEV_SPLIT_NAMES, build_toy_experiment_manifest, validate_toy_experiment_manifest)  # noqa: F401
from .mask_decoder import (MASK_QUERIES, ObjectMaskDecoder, decode_predicted_masks, hungarian_match_masks,  # noqa: F401
                           mask_bce_dice_loss, mask_iou_matrix, pool_predicted_objects,
                           predict_object_masks, segmentation_quality_from_predictions, train_mask_decoder)
from .harness import g12_spec, run_fixture_harness  # noqa: F401
from .relation_head import (RelationHead, answer_query, predict_matrix, predict_relations,  # noqa: F401
                            relation_targets, train_relation_head)
from .splits import (SEALED_NAMES, SPLIT_NAMES, SplitPlan, assert_sealed_untouched,  # noqa: F401
                     assert_toy_reserved_holdout_untouched, balance_report, build_split_plan,
                     scene_relation_combos, sealed_ids, select_held_out_combinations,
                     select_held_out_relations, select_instance_holdout, toy_reserved_ids,
                     validate_split_plan)
