"""TripoSR reverses the vertex order it gets back, so its surface extractor must hand it reversed axes."""
import numpy as np
import pytest

pytest.importorskip("skimage")
torch = pytest.importorskip("torch")

from rhan.hypotheses.triposr import marching_cubes_for_triposr  # noqa: E402


def test_after_triposr_flips_the_order_axes_and_orientation_are_right():
    # TripoSR hands the extractor (density - threshold): positive inside the object.
    level = -torch.ones(32, 32, 32)
    level[4:28, 10:22, 14:18] = 1.0            # a box with a different size on every axis
    verts, faces = marching_cubes_for_triposr(level, 0.0)
    v, f = verts.numpy()[:, [2, 1, 0]], faces.numpy()      # what TripoSR does next
    np.testing.assert_allclose(np.ptp(v, axis=0), [24, 12, 4], atol=1.01)
    volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    assert volume > 0                          # triangles face outwards
