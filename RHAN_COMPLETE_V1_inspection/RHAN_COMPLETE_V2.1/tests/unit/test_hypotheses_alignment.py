"""Comparing 3D backends: units and axes differ between models; hidden points never steer alignment."""
import numpy as np

from rhan.hypotheses.bakeoff import align_rigid, bakeoff, chamfer_distance
from rhan.hypotheses.generator import crop_foreground, sample_surface


def _shape(n=600):
    rng = np.random.default_rng(0)
    return rng.random((n, 3)) * np.array([1.0, 0.6, 0.3])


def test_other_units_and_axes_are_recovered_only_when_asked():
    gt = _shape()
    pred = 2.5 * np.stack([gt[:, 2], gt[:, 0], gt[:, 1]], 1) + 3.0
    plain = chamfer_distance(align_rigid(pred, gt), gt)
    full = chamfer_distance(align_rigid(pred, gt, allow_scale=True, rotation_starts=True), gt)
    assert full < 1e-6 < plain
    report = bakeoff({"m": pred}, gt, allow_scale=True, rotation_starts=True)
    assert report.scores[0].full_object < 1e-6 and "scale: True" in report.alignment


def test_large_point_sets_do_not_need_a_full_distance_matrix():
    a = np.random.default_rng(1).random((20000, 3))
    assert chamfer_distance(a, a) == 0.0


def test_surface_sampling_follows_area_not_vertex_count():
    v = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [10, 0, 0], [11, 0, 0], [10, 1, 0]], float)
    pts = sample_surface(v, [[0, 1, 2], [3, 4, 5]], 2000)
    assert 0.85 < (pts[:, 0] < 5).mean() < 0.95


def test_foreground_is_cropped_and_centred():
    img = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[10:44, 60:77] = True
    out = crop_foreground(img, mask)
    assert out.shape == (40, 40, 3) and (out == 0).all(-1).sum() == 34 * 17
