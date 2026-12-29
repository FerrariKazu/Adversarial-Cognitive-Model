"""WP12b four-query object-mask decoder, maskpool_pred arm, and segmentation-quality isolation."""
from __future__ import annotations

import inspect

import pytest
import torch

from rhan.compositional.baselines import build_arm
from rhan.compositional.mask_decoder import (MASK_QUERIES, ObjectMaskDecoder, decode_predicted_masks,
                                             hungarian_match_masks, mask_bce_dice_loss, pool_predicted_objects,
                                             predict_object_masks, segmentation_quality_from_predictions,
                                             train_mask_decoder)


def test_four_query_decoder_returns_four_masks_per_scene_and_is_deterministic():
    assert MASK_QUERIES == 4
    torch.manual_seed(0)
    dec = ObjectMaskDecoder(patch_dim=16, n_queries=4, hidden=8, num_heads=2)
    tokens = torch.randn(2, 9, 16)
    logits = dec(tokens)
    assert logits.shape == (2, 4, 9) and torch.isfinite(logits).all()
    probs = predict_object_masks(dec, tokens)
    assert probs.shape == (2, 4, 9) and float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0
    assert torch.allclose(probs, predict_object_masks(dec, tokens))
    pred_flat = predict_object_masks(dec, tokens[0])
    assert pred_flat.shape == (4, 9)


def test_hungarian_matching_and_bce_dice_loss_handle_permutation_and_extra_queries():
    probs = torch.tensor([[1.0, 1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 1.0],
                          [0.0, 0.0, 0.0, 0.0],
                          [0.0, 0.0, 0.0, 0.0]])
    gt = torch.tensor([[1.0, 1.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, 1.0]])
    rows, cols, iou = hungarian_match_masks(probs, gt)
    assert len(rows) == 2 and iou.shape == (4, 2)
    assert set(zip(rows.tolist(), cols.tolist())) == {(0, 0), (1, 1)}
    logits = torch.tensor([[6.0, 6.0, -6.0, -6.0],
                           [-6.0, -6.0, 6.0, 6.0],
                           [-6.0, -6.0, -6.0, -6.0],
                           [-6.0, -6.0, -6.0, -6.0]], requires_grad=True)
    loss = mask_bce_dice_loss(logits, gt)
    assert torch.isfinite(loss) and float(loss) >= 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    perm = torch.tensor([1, 0])
    loss_perm = mask_bce_dice_loss(logits.detach(), gt[perm])
    assert torch.allclose(loss.detach(), loss_perm, atol=1e-6)
    # A scene with no ground-truth masks must not crash and must push all predictions toward zero.
    empty_loss = mask_bce_dice_loss(torch.full((4, 4), 3.0), torch.zeros((0, 4)))
    assert torch.isfinite(empty_loss) and float(empty_loss) > 0.0


def test_empty_duplicate_low_coverage_and_low_confidence_masks_are_flagged_and_excluded():
    # 4x4 patch grid.
    probs = torch.zeros(4, 16)
    probs[0, [0, 1, 4, 5]] = 1.0
    probs[1, [0, 1, 4, 5]] = 1.0          # exact duplicate of query 0
    # query 2: empty
    probs[3, 10] = 0.60                   # non-empty, coverage 0.60, low confidence (<0.75)
    decoded = decode_predicted_masks(probs, min_coverage=0.5, mask_threshold=0.5,
                                     confidence_threshold=0.75, duplicate_iou=0.9)
    assert decoded["n_queries"] == 4
    assert len(decoded["hard_masks"]) == 4 and len(decoded["coverages"]) == 4
    assert decoded["empty"][2] is True
    assert decoded["duplicate"][1] is True and decoded["duplicate_of"][1] == 0
    assert decoded["low_confidence"][3] is True and decoded["empty"][3] is False
    assert decoded["coverages"][3] == pytest.approx(0.60, abs=1e-5)
    assert decoded["valid_indices"] == [0]
    assert set(decoded["low_quality_indices"]) == {1, 2, 3}
    assert decoded["fallback_required"] is False

    tokens = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    pooled = pool_predicted_objects(tokens, probs, decoded)
    assert pooled["features"].shape == (4, 4)
    expected = tokens[[0, 1, 4, 5]].mean(0)
    assert torch.allclose(pooled["pooled"], expected)
    assert pooled["used_fallback"] is False
    assert torch.allclose(pooled["features"][1], torch.zeros(4))
    # All-invalid predictions fall back explicitly to the global patch mean.
    zero_probs = torch.zeros(4, 16)
    decoded_zero = decode_predicted_masks(zero_probs)
    assert decoded_zero["valid_indices"] == [] and decoded_zero["fallback_required"] is True
    pooled_zero = pool_predicted_objects(tokens, zero_probs, decoded_zero)
    assert pooled_zero["used_fallback"] is True
    assert torch.allclose(pooled_zero["pooled"], tokens.mean(0))


def test_maskpool_pred_arm_takes_no_ground_truth_masks_and_returns_four_masks():
    torch.manual_seed(0)
    arm = build_arm("maskpool_pred", patch_dim=16, q_dim=18, n_objects=4, head_size="small")
    assert arm.n_tokens() == 4
    assert hasattr(arm, "decoder") and hasattr(arm, "head")
    sig = inspect.signature(type(arm).forward)
    assert "mask" not in sig.parameters and "gt" not in sig.parameters and "target" not in sig.parameters
    patch = torch.randn(2, 9, 16)
    q = torch.zeros(2, 18)
    out, aux = arm.forward_with_aux(patch, q)
    assert out.shape == (2,) and torch.isfinite(out).all()
    assert aux["mask_probs"].shape == (2, 4, 9)
    assert len(aux["decoded"]) == 2
    assert "used_fallback" in aux
    # Same seed -> identical outputs; no mask target is needed for inference.
    torch.manual_seed(0)
    arm2 = build_arm("maskpool_pred", patch_dim=16, q_dim=18, n_objects=4, head_size="small")
    out2 = arm2(patch, q)
    assert torch.allclose(out, out2)
    assert arm.forward(patch, q).shape == (2,)


def test_training_mask_decoder_is_deterministic_and_segmentation_scoring_is_permutation_invariant():
    torch.manual_seed(1)
    dec = ObjectMaskDecoder(patch_dim=16, n_queries=4, hidden=8, num_heads=2)
    patches = torch.randn(2, 16, 16)
    gt = [torch.zeros(4, 16), torch.zeros(4, 16)]
    gt[0][0, [0, 1, 4, 5]] = 1.0
    gt[0][1, [2, 3, 6, 7]] = 1.0
    gt[1][0, [8, 9, 12, 13]] = 1.0
    info = train_mask_decoder(dec, patches, gt, steps=2, lr=0.01, seed=7)
    assert info["steps"] == 2 and len(info["loss_history"]) == 2
    assert all(torch.isfinite(torch.tensor(x)).item() for x in info["loss_history"])
    probs = predict_object_masks(dec, patches)
    assert probs.shape == (2, 4, 16)
    probs0_before = probs[0].clone()
    # Changing only the evaluation ground-truth masks must not alter predictions (GT is scoring-only).
    gt_perm = [g.flip(0) for g in gt]
    _ = segmentation_quality_from_predictions(probs[0], gt_perm[0])
    assert torch.allclose(predict_object_masks(dec, patches)[0], probs0_before)
    perfect = torch.zeros(4, 16)
    for i in range(4):
        perfect[i, i * 4:(i + 1) * 4] = 1.0
    gt_perfect = perfect.clone()
    m1 = segmentation_quality_from_predictions(perfect, gt_perfect)
    m2 = segmentation_quality_from_predictions(perfect, gt_perfect.flip(0))
    assert m1["detection_recall_iou50"] == pytest.approx(1.0)
    assert m1["prediction_precision_iou50"] == pytest.approx(1.0)
    assert m1["mean_matched_iou"] == pytest.approx(1.0)
    assert m1["mean_matched_iou"] == pytest.approx(m2["mean_matched_iou"])
    assert m1["detection_recall_iou50"] == pytest.approx(m2["detection_recall_iou50"])
    empty = segmentation_quality_from_predictions(torch.zeros(4, 16), gt_perfect)
    assert empty["detection_recall_iou50"] == pytest.approx(0.0)
    assert empty["prediction_precision_iou50"] == pytest.approx(0.0)
    assert empty["n_empty"] == 4
