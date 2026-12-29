"""WP12b toy-image sanity pilot: complete manifest, nested ladder, inductive k-means, maskpool_pred, accounting."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rhan.compositional.baselines import ARM_NAMES, DIAGNOSTIC_ARM_NAMES, assign_to_codebook
from rhan.compositional.toy_pilot import ToyPilotConfig, _collate, _fit_inductive_codebook, render_toy_summary, run_toy_pilot


def _tiny_config() -> ToyPilotConfig:
    return ToyPilotConfig(seed=7, n_train_groups_per_rung=8, n_eval_groups_per_split=8,
                          views_per_scene=1, n_objects=4, image_size=48, patch_size=16,
                          backbone_dim=16, max_steps=2, min_steps=1, patience=1,
                          bootstrap_resamples=4, mask_decoder_hidden=8, mask_num_heads=2)


def test_config_hash_is_stable_and_seed_sensitive():
    a, b, c = ToyPilotConfig(), ToyPilotConfig(), ToyPilotConfig(seed=8)
    assert a.config_hash() == b.config_hash() and a.config_hash() != c.config_hash()
    assert len(a.config_hash()) == 64
    assert a.n_train_groups_per_rung == 500 and a.n_eval_groups_per_split == 200
    assert a.oracle_min_acceptance == 1.0 and a.train_fractions == (0.8, 0.4, 0.2)


def test_toy_sanity_pilot_runs_checks_is_reproducible_and_never_claims_evidence():
    cfg = _tiny_config()
    p1 = run_toy_pilot(cfg)
    p2 = run_toy_pilot(cfg)
    assert p1 == p2, "the same configuration must produce the same payload"
    assert p1["harness"] == "g12-toy-sanity/2"
    assert p1["status"] == "WP12B_SANITY" and p1["scope"] == "sanity"
    assert p1["counts_as_evidence"] is False
    assert p1["threshold"] is None and p1["gate_status"] == "BLOCKED"
    assert p1["config"]["seed"] == 7 and p1["config_hash"] == cfg.config_hash()
    sanity = p1["sanity"]
    assert sanity["ok"] is True, sanity
    for key in ("split_plan_valid", "required_splits_present", "all_dev_splits_present",
                "eval_split_scene_ids_disjoint", "eval_split_groups_disjoint",
                "manifest_valid", "manifest_complete_all_scenes_accounted",
                "manifest_training_is_plan_train", "manifest_no_external_training_scenes",
                "manifest_identities_complete", "rungs_nested",
                "rungs_combination_allowed_match", "rungs_allowed_sets_strictly_nested",
                "rungs_equal_scene_and_question_counts", "rungs_attribute_coverage",
                "rungs_only_rung_combinations",
                "rungs_share_development_scenes_and_questions", "rungs_use_only_training_scenes",
                "held_out_absent_from_train", "held_out_relations_absent_from_train",
                "held_out_instances_absent_from_train", "held_out_objects_absent_from_dev_familiar",
                "held_out_relations_absent_from_dev_familiar", "held_out_instances_absent_from_dev_in",
                "toy_reserved_holdout_hash_unchanged", "toy_reserved_holdout_untouched",
                "features_deterministic", "all_seven_arms_accounted",
                "capacity_dense_reduced_eq_maskpool_gt", "maskpool_pred_executable",
                "maskpool_pred_four_queries", "maskpool_pred_eval_gt_isolated",
                "kmeans_inductive_fit_on_train_only", "kmeans_transductive_excluded_from_primary",
                "parameter_accounting_complete", "segmentation_quality_reported_separately",
                "oracle_is_analytic_upper_bound", "oracle_ok"):
        assert sanity[key] is True, key
    assert sanity["toy_reserved_holdout_contents_inspected"] is False
    assert sanity["oracle_min_acceptance"] == 1.0 and "oracle_ceiling" not in sanity
    assert sanity["oracle_dev_in_accuracy"] >= sanity["oracle_min_acceptance"]
    assert sanity["oracle_eq_1_on_every_split"] is True
    assert sanity["oracle_ok"] is True
    assert p1["toy_reserved_holdout_hash"] == p1["experiment_manifest"]["toy_reserved_holdout"]["hash"]

    assert set(p1["arms"]) == set(ARM_NAMES)
    for arm in ARM_NAMES:
        by_head = p1["arms"][arm]
        assert set(by_head) == {"small", "large"}
        for head_size in ("small", "large"):
            entry = by_head[head_size]
            assert set(entry) >= {"params", "representation_params", "downstream_head_params",
                                  "frozen_backbone_params", "token_capacity", "status", "executable"}
            assert entry["params"] >= 0 and entry["executable"] is True
    assert p1["arms"]["maskpool_pred"]["small"]["status"] == "trained"
    assert p1["arms"]["maskpool_pred"]["small"]["token_capacity"] == 4
    assert p1["arms"]["maskpool_pred"]["small"]["params"] > 0
    assert p1["arms"]["oracle_attrs"]["small"]["status"] == "oracle"
    assert p1["arms"]["dense_reduced"]["small"]["downstream_head_params"] == \
        p1["arms"]["maskpool_gt"]["small"]["downstream_head_params"]
    assert p1["arms"]["dense_reduced"]["small"]["params"] != p1["arms"]["maskpool_gt"]["small"]["params"]
    assert p1["arms"]["dense_reduced"]["small"]["representation_params"] > 0
    assert p1["arms"]["maskpool_gt"]["small"]["representation_params"] == 0
    assert set(p1["diagnostics"]) >= {"kmeans_128_transductive"}
    assert p1["diagnostics"]["kmeans_128_transductive"]["primary_comparison"] is False
    assert "kmeans_128_transductive" not in p1["arms"]

    assert [r["name"] for r in p1["rungs"]] == ["rung-80", "rung-40", "rung-20"]
    assert [r["train_fraction"] for r in p1["rungs"]] == [0.8, 0.4, 0.2]
    eval_scene_sets = []
    eval_question_sets = []
    for ri, rung in enumerate(p1["rungs"]):
        assert set(rung["arms"]) == set(ARM_NAMES)
        assert rung["n_train_groups"] > 0 and rung["n_train_scenes"] > 0
        assert "kmeans_128_transductive" not in rung["arms"]
        assert rung["kmeans_codebook"]["fit_split"] == "train"
        assert rung["kmeans_codebook"]["fit_scene_ids"] == rung["train_scene_ids"]
        assert not (set(rung["kmeans_codebook"]["fit_scene_ids"]) & set(rung["eval_scene_ids"]))
        assert rung["mask_decoder_training"]["train_scene_ids"] == rung["train_scene_ids"]
        assert rung["mask_decoder_training"]["eval_masks_used"] is False
        assert rung["mask_decoder_training"]["n_queries"] == 4
        assert rung["segmentation_quality"] and set(rung["segmentation_quality"]) == {
            "dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance"}
        for split_name, seg in rung["segmentation_quality"].items():
            assert "detection_recall_iou50" in seg and "mean_matched_iou" in seg
            assert "accuracy" not in seg and "relation_accuracy" not in seg
        for arm in ARM_NAMES:
            for head_size in ("small", "large"):
                entry = rung["arms"][arm][head_size]
                if arm == "oracle_attrs":
                    assert entry["status"] == "oracle" and entry["params"] == 0
                    assert entry["metrics"]["dev-in"]["accuracy"] == 1.0
                else:
                    assert entry["status"] == "ok"
                    assert entry["metrics"]["dev-in"]["n_questions"] > 0
                    assert 0.0 <= entry["metrics"]["dev-in"]["accuracy"] <= 1.0
        eval_scene_sets.append(set(rung["eval_scene_ids"]))
        eval_question_sets.append(set(rung["eval_question_ids"]))
    assert eval_scene_sets[0] == eval_scene_sets[1] == eval_scene_sets[2]
    assert eval_question_sets[0] == eval_question_sets[1] == eval_question_sets[2]
    scene_counts = [r["n_train_scenes"] for r in p1["rungs"]]
    q_counts = [r["n_train_questions"] for r in p1["rungs"]]
    assert scene_counts[0] == scene_counts[1] == scene_counts[2]
    assert q_counts[0] == q_counts[1] == q_counts[2]
    assert "parameter_accounting" in p1 and set(p1["parameter_accounting"]) == set(ARM_NAMES)

    text = render_toy_summary(p1)
    assert "counts_as_evidence=False" in text and "SANITY OK" in text
    assert "oracle" in text.lower() and "maskpool_pred" in text and "kmeans_128_transductive" in text
    assert "toy_reserved_holdout" in text
    json.dumps(p1, allow_nan=False)


def test_scene_accounting_and_manifest_cover_all_scenes_without_external_training():
    cfg = _tiny_config()
    p = run_toy_pilot(cfg)
    acc = p["scene_accounting"]
    manifest = p["experiment_manifest"]
    parts = acc["partitions"]
    assert p["n_train_scenes_total"] == len(manifest["training"]["scene_ids"]) == p["split_sizes"]["train"]
    assert p["n_train_groups_total"] == len(manifest["training"]["group_ids"])
    assert acc["eval_pool"]["train_scene_records_used_for_arm_training"] == p["n_train_scenes_total"]
    assert acc["eval_pool"]["n_scenes"] == p["n_eval_scenes"]
    assert acc["totals"]["n_generated_scene_records"] == p["n_eval_scenes"]
    # split-plan train is now the actual training kernel; no unused external rung scenes remain.
    assert parts["train"]["used_for_arm_training"] is True
    assert manifest["training"]["external_training_scenes"] == []
    for rung in p["rungs"]:
        part = parts[rung["name"]]
        assert part["used_for_arm_training"] is True
        assert part["n_scenes"] == rung["n_train_scenes"]
        assert part["n_questions"] == rung["n_train_questions"]
    for name in ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance"):
        part = parts[name]
        assert part["evaluated"] is True and part["used_for_arm_training"] is False
        assert part["n_scenes"] == p["split_sizes"][name]
        assert part["n_views"] == part["n_scenes"]
        assert part["n_groups"] > 0 and part["n_object_instances"] == cfg.n_objects * part["n_groups"]
        assert part["n_object_observations"] == cfg.n_objects * part["n_views"]
        assert part["n_questions"] == part["n_attribute_questions"] + part["n_relation_questions"]
    # Reserved toy holdout is reported under its new name and is opaque.
    reserved = parts["toy_reserved_holdout"]
    assert reserved["contents_inspected"] is False
    assert reserved["n_scene_ids_reserved"] == p["split_sizes"]["toy_reserved_holdout"]
    assert "n_questions" not in reserved
    assert not any(k.startswith("sealed-") for k in parts)
    assert not any(k.startswith("sealed-") for k in p["split_sizes"])
    assert acc["eval_pool"]["toy_reserved_holdout_reserved_scene_ids"] == reserved["n_scene_ids_reserved"]
    assert acc["eval_pool"]["unused_scenes"] == p["split_sizes"]["unused"]
    assert sum(p["split_sizes"][n] for n in ("train", "dev-in", "dev-comp-easy", "dev-comp-hard",
                                            "dev-comp-rel", "dev-instance", "unused", "toy_reserved_holdout")) == p["n_eval_scenes"]
    assert "sealed-" not in json.dumps(p)
    json.dumps(manifest, allow_nan=False)


def test_kmeans_codebook_helper_cannot_be_influenced_by_development_features():
    cfg = _tiny_config()
    rng = np.random.default_rng(0)
    data = {
        "train-0": {"patch": rng.normal(size=(9, 8)).astype(np.float32)},
        "train-1": {"patch": rng.normal(size=(9, 8)).astype(np.float32)},
        "dev-in-0": {"patch": rng.normal(size=(9, 8)).astype(np.float32)},
    }
    c1, info1 = _fit_inductive_codebook(["train-0", "train-1"], data, cfg, "helper")
    data["dev-in-0"]["patch"] = data["dev-in-0"]["patch"] + 1000.0
    c2, info2 = _fit_inductive_codebook(["train-0", "train-1"], data, cfg, "helper")
    assert np.array_equal(c1, c2)
    assert info1 == info2
    assert info1["fit_scene_ids"] == ["train-0", "train-1"]
    assert info1["n_fit_tokens"] == 18 and info1["k_requested"] == 128
    assert info1["k_effective"] == 18
    f = assign_to_codebook(np.stack([data["dev-in-0"]["patch"]]), c1)
    assert f.shape == (1, 8) and np.array_equal(c1, c2)


def test_maskpool_pred_collate_never_includes_evaluation_ground_truth_masks_or_objects():
    s = SimpleNamespace(scene_id="dev-scene", q_vec=np.zeros(18, dtype=np.float32))
    data = {"dev-scene": {
        "patch": np.zeros((4, 8), dtype=np.float32),
        "centers": np.zeros((2, 8), dtype=np.float32),
        "objects": np.ones((4, 8), dtype=np.float32),   # would be GT mask-pooled oracle features
    }}
    batch = _collate("maskpool_pred", [s], data)
    assert set(batch) == {"q", "patch"}
    assert "objects" not in batch and "masks" not in batch and "gt" not in batch
    gt_batch = _collate("maskpool_gt", [s], data)
    assert set(gt_batch) == {"q", "objects"}


def test_existing_default_run_identity_and_g12_gate_invariants_are_preserved():
    from rhan.orchestration.configs import RunConfig
    from rhan.evaluation import GateStatus, default_gate_specs, evaluate_gate

    assert RunConfig().identity_hash() == "11b15c29bc4016d4"
    spec = default_gate_specs()["G12"]
    assert not spec.is_frozen
    assert all(c.threshold is None for c in spec.criteria)
    assert spec.min_clusters is None and spec.derivation == "UNSPECIFIED"
    assert set(spec.invariants) == {"scene_splits_disjoint", "held_out_combinations_absent_from_train",
                                   "relation_head_uses_learned_representations",
                                   "queries_use_predicted_relations_only"}
    report = evaluate_gate(spec, {}, {name: True for name in spec.invariants}, n_clusters=10,
                           scope="development", now="2026-01-01T00:00:00Z")
    assert report.status == GateStatus.BLOCKED and report.counts_as_evidence is False
    assert any("not frozen" in reason for reason in report.reasons)


def test_generated_outputs_do_not_import_the_evidence_ledger_or_orchestration():
    root = Path(__file__).resolve().parents[2] / "rhan" / "compositional"
    for name in ("generator.py", "image_features.py", "baselines.py", "toy_pilot.py", "manifest.py", "mask_decoder.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
        hits = [m for m in modules if "ledger" in m or "orchestration" in m]
        assert not hits, (name, hits)
