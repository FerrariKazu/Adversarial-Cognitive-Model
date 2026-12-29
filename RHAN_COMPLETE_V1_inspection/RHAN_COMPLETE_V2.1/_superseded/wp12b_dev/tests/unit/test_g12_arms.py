import pytest
import torch
from rhan.compositional.baselines import (
    build_arm, MaskPoolPredNotImplemented, kmeans_128_centers,
)


def test_capacity_matching_dense_reduced_vs_maskpool_gt():
    a = build_arm("dense_reduced", n_objects=4, head_size="small")
    b = build_arm("maskpool_gt", n_objects=4, head_size="small")
    assert a.n_tokens() == b.n_tokens() == 4


def test_maskpool_pred_raises():
    m = build_arm("maskpool_pred")
    with pytest.raises(MaskPoolPredNotImplemented):
        m(torch.zeros(1, 4, 4), torch.zeros(1, 4))


def test_arm_param_counts_vary_by_head():
    small = build_arm("dense_xattn", head_size="small")
    large = build_arm("dense_xattn", head_size="large")
    assert large.trainable_params() > small.trainable_params()
