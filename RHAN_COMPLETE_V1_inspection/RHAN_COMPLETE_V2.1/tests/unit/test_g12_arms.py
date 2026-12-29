"""WP12b seven image-path arms, inductive k-means, common relation head, and parameter accounting."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rhan.compositional.baselines import (ARM_NAMES, DIAGNOSTIC_ARM_NAMES, arm_names, arm_param_counts,
                                           arm_parameter_breakdown, assign_to_codebook, build_arm,
                                           common_head_parameter_count, fit_kmeans_codebook, kmeans_128_centers)
from rhan.compositional.generator import answer_question, generate_questions, generate_toy_scenes, question_vocab
from rhan.core.errors import ConfigError


def test_exactly_seven_primary_arms_are_registered_and_build_for_both_head_sizes():
    assert arm_names() == ARM_NAMES and len(ARM_NAMES) == 7
    assert set(ARM_NAMES) == {"oracle_attrs", "prior_only", "dense_xattn", "dense_reduced",
                              "kmeans_128", "maskpool_gt", "maskpool_pred"}
    assert DIAGNOSTIC_ARM_NAMES == ("kmeans_128_transductive",)
    assert not (set(DIAGNOSTIC_ARM_NAMES) & set(ARM_NAMES))
    for arm in ARM_NAMES:
        for head_size in ("small", "large"):
            assert build_arm(arm, head_size=head_size) is not None
            assert arm_param_counts(arm, head_size=head_size) >= 0
    assert build_arm("kmeans_128_transductive") is not None
    with pytest.raises(ConfigError):
        build_arm("not_an_arm")


def test_capacity_matching_for_feature_arms_and_executability_of_maskpool_pred():
    for head_size in ("small", "large"):
        a = build_arm("dense_reduced", n_objects=4, head_size=head_size)
        b = build_arm("maskpool_gt", n_objects=4, head_size=head_size)
        c = build_arm("maskpool_pred", n_objects=4, head_size=head_size)
        assert a.n_tokens() == b.n_tokens() == c.n_tokens() == 4
        assert build_arm("kmeans_128").n_tokens() == 128
        assert build_arm("oracle_attrs").trainable_params() == 0
        assert build_arm("maskpool_pred", head_size=head_size).trainable_params() > 0


def test_common_head_parameter_counts_and_arm_totals_are_reported_numerically():
    q_dim = len(question_vocab())
    assert q_dim == 18
    assert common_head_parameter_count(82, "small") == 82 + 1
    assert common_head_parameter_count(82, "large") == 82 * 128 + 128 + 128 + 1
    assert common_head_parameter_count(18, "small") == q_dim + 1
    assert common_head_parameter_count(18, "large") == q_dim * 128 + 128 + 128 + 1
    assert arm_param_counts("oracle_attrs", "small", q_dim=q_dim) == 0
    assert arm_param_counts("prior_only", "small", q_dim=q_dim) == q_dim + 1
    assert arm_param_counts("prior_only", "large", q_dim=q_dim) == q_dim * 128 + 128 + 128 + 1
    for arm in ("prior_only", "dense_xattn", "dense_reduced", "kmeans_128", "maskpool_gt", "maskpool_pred"):
        assert arm_param_counts(arm, "large", q_dim=q_dim) > arm_param_counts(arm, "small", q_dim=q_dim)
    for head_size, expected_head in (("small", 83), ("large", 10753)):
        heads = {arm: arm_parameter_breakdown(arm, head_size, patch_dim=64, q_dim=18, n_objects=4,
                                              frozen_backbone_params=49152, patch_tokens=36)["downstream_head_params"]
                 for arm in ("dense_xattn", "dense_reduced", "kmeans_128", "maskpool_gt", "maskpool_pred")}
        assert set(heads.values()) == {expected_head}, heads
        assert arm_parameter_breakdown("prior_only", head_size, patch_dim=64, q_dim=18, n_objects=4,
                                       frozen_backbone_params=49152)["downstream_head_params"] == (
            19 if head_size == "small" else 2561)
    with pytest.raises(ConfigError):
        common_head_parameter_count(82, "huge")


def test_parameter_accounting_resolves_dense_reduced_vs_maskpool_gt_inconsistency():
    kw = dict(patch_dim=64, q_dim=18, n_objects=4, frozen_backbone_params=49152, patch_tokens=36)
    red = arm_parameter_breakdown("dense_reduced", "small", **kw)
    gt = arm_parameter_breakdown("maskpool_gt", "small", **kw)
    assert red["downstream_head_params"] == gt["downstream_head_params"] == 83
    assert red["token_capacity"] == gt["token_capacity"] == 4
    assert red["representation_params"] > 0
    assert gt["representation_params"] == 0
    assert red["total_trainable_params"] == gt["total_trainable_params"] + red["representation_params"]
    assert red["total_trainable_params"] != gt["total_trainable_params"]
    assert red["frozen_backbone_params"] == gt["frozen_backbone_params"] == 49152
    assert red["total_trainable_params"] == arm_param_counts("dense_reduced", "small", patch_dim=64,
                                                             q_dim=18, n_objects=4)
    assert gt["total_trainable_params"] == arm_param_counts("maskpool_gt", "small", patch_dim=64,
                                                            q_dim=18, n_objects=4)
    # Unavoidable differences are explicit, not hidden behind a "parameter-matched" claim.
    xattn = arm_parameter_breakdown("dense_xattn", "small", **kw)
    assert xattn["representation_params"] < red["representation_params"]
    assert xattn["token_capacity"] == 36
    km = arm_parameter_breakdown("kmeans_128", "small", effective_tokens=90, **kw)
    assert km["representation_params"] == 0 and km["token_capacity"] == 90
    assert km["n_tokens_requested"] == 128
    pred = arm_parameter_breakdown("maskpool_pred", "small", **kw)
    assert pred["representation_params"] > 0 and pred["downstream_head_params"] == 83
    assert pred["token_capacity"] == 4
    prior = arm_parameter_breakdown("prior_only", "small", **kw)
    assert prior["frozen_backbone_params"] == 0 and prior["representation_params"] == 0
    oracle = arm_parameter_breakdown("oracle_attrs", "small", **kw)
    assert oracle["total_trainable_params"] == 0 and oracle["frozen_backbone_params"] == 0


def test_every_learned_arm_forward_shape_is_finite_and_deterministic():
    torch.manual_seed(0)
    q_dim = len(question_vocab())
    q = torch.zeros(2, q_dim)
    patch = torch.randn(2, 5, 64)
    centers = torch.randn(2, 8, 64)
    induced = torch.randn(2, 64)
    objects = torch.randn(2, 4, 64)
    calls = {
        "prior_only": lambda m: m(q),
        "dense_xattn": lambda m: m(patch, q),
        "dense_reduced": lambda m: m(patch, q),
        "kmeans_128": lambda m: m(induced, q),
        "maskpool_gt": lambda m: m(objects, q),
        "maskpool_pred": lambda m: m(patch, q),
    }
    for arm, call in calls.items():
        for head_size in ("small", "large"):
            torch.manual_seed(1)
            m1 = build_arm(arm, head_size=head_size)
            torch.manual_seed(1)
            m2 = build_arm(arm, head_size=head_size)
            out1, out2 = call(m1), call(m2)
            assert out1.shape == (2,), (arm, head_size, out1.shape)
            assert torch.isfinite(out1).all()
            assert torch.allclose(out1, out2), "identically seeded arms must agree"
    # Backward-compatible 3-D cluster-centre input still works for the diagnostic k-means arm.
    km = build_arm("kmeans_128_transductive")
    out = km(centers, q)
    assert out.shape == (2,) and torch.isfinite(out).all()


def test_inductive_kmeans_codebook_is_train_only_frozen_and_deterministic():
    rng = np.random.default_rng(0)
    train_tokens = rng.normal(size=(40, 8)).astype(np.float32)
    c1 = fit_kmeans_codebook(train_tokens, n_clusters=8, seed=3, n_iter=5)
    c2 = fit_kmeans_codebook(train_tokens, n_clusters=8, seed=3, n_iter=5)
    assert c1.shape == (8, 8) and np.array_equal(c1, c2)
    c_before = c1.copy()
    # Dev/test features are only assigned to the frozen centroids; they cannot move them.
    dev_tokens = rng.normal(size=(3, 5, 8)).astype(np.float32) + 10.0
    f1 = assign_to_codebook(dev_tokens, c1)
    f2 = assign_to_codebook(dev_tokens[:1], c1)
    assert f1.shape == (3, 8) and f2.shape == (1, 8)
    assert np.array_equal(c1, c_before)
    assert np.array_equal(f1[:1], f2)
    # Put every token of scene 0 exactly on a centroid far from its old assigned mean.
    far = int(np.argmax(((c1 - f1[0]) ** 2).sum(axis=1)))
    dev_tokens[0] = c1[far]
    f3 = assign_to_codebook(dev_tokens, c1)
    assert np.array_equal(f3[1:], f1[1:]) and not np.allclose(f3[0], f1[0])
    assert np.allclose(f3[0], c1[far])
    assert np.array_equal(c1, c_before)
    # A different centroid seed would move the codebook; the centroid count is capped by training tokens.
    c_other = fit_kmeans_codebook(train_tokens, n_clusters=8, seed=4, n_iter=5)
    assert not np.allclose(c1, c_other)
    capped = fit_kmeans_codebook(train_tokens[:3], n_clusters=8, seed=3)
    assert capped.shape == (3, 8)
    with pytest.raises(ValueError):
        fit_kmeans_codebook(np.zeros((0, 8), dtype=np.float32), n_clusters=8)
    # Transductive per-scene clustering remains available under its separate diagnostic name.
    centers = kmeans_128_centers(dev_tokens, n_clusters=128, seed=3)
    assert centers.shape == (3, 5, 8)


def test_oracle_arm_answers_analytically_without_parameters():
    sc = generate_toy_scenes(1, seed=1, views_per_scene=1, n_objects_range=(3, 3), image_size=48)[0]
    arm = build_arm("oracle_attrs")
    for text, ans in generate_questions(sc):
        assert arm.predict(sc, text) == answer_question(sc, text) == ans
    assert arm.trainable_params() == 0


def test_kmeans_centers_transductive_is_deterministic_capped_and_seeded():
    toks = np.random.default_rng(0).normal(size=(2, 6, 4)).astype(np.float32)
    c1 = kmeans_128_centers(toks, n_clusters=128, seed=3)
    c2 = kmeans_128_centers(toks, n_clusters=128, seed=3)
    assert c1.shape == (2, 6, 4) and np.array_equal(c1, c2)
    c3 = kmeans_128_centers(toks, n_clusters=3, seed=3)
    c4 = kmeans_128_centers(toks, n_clusters=3, seed=4)
    assert c3.shape == (2, 3, 4) and c4.shape == (2, 3, 4)
    assert not np.array_equal(c3, c4)
    with pytest.raises(ValueError):
        kmeans_128_centers(np.zeros((2, 0, 4), dtype=np.float32))
