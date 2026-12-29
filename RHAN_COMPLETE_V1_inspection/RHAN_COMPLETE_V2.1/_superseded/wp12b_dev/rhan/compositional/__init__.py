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
from .baselines import (MajorityPrior, baseline_names, per_scene_accuracy, predict_baseline,  # noqa: F401
                        train_baseline, ARM_NAMES, arm_names, build_arm, arm_param_counts)
from .generator import (generate_toy_scenes, generate_scenes, combination_ladder,  # noqa: F401
                        write_toy_scenes, ToyScene, ToyObject)
from .image_features import (StubBackbone, DinoV2Backbone, extract_image_features,  # noqa: F401
                             FeatureCache, DINOV2_SMALL_REVISION)
from .fixture import (COLORS, MATERIALS, PREDICATES, SHAPES, SIZES, FixtureObject, FixtureRelation,  # noqa: F401
                      FixtureScene, all_attribute_triples, generate_fixture_scenes, scene_object_features)
from .harness import g12_spec, run_fixture_harness  # noqa: F401
from .relation_head import (RelationHead, answer_query, predict_matrix, predict_relations,  # noqa: F401
                            relation_targets, train_relation_head)
from .splits import (SEALED_NAMES, SPLIT_NAMES, SplitPlan, assert_sealed_untouched, balance_report,  # noqa: F401
                     build_split_plan, scene_relation_combos, sealed_ids, select_held_out_combinations,
                     select_held_out_relations, select_instance_holdout, validate_split_plan)
