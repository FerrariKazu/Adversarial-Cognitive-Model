import numpy as np

from rhan.hypotheses.agreement import next_best_view, support_map, view_direction, visible_from


def _sphere(n=20000, seed=0):
    p = np.random.default_rng(seed).normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def test_only_the_near_side_is_visible():
    p = _sphere()
    seen = visible_from(p, view_direction(0, 0))        # camera on +z
    assert p[seen][:, 2].min() > -0.25 and (p[p[:, 2] > 0.5].shape[0] * 0.9) < seen[p[:, 2] > 0.5].sum()


def test_disagreement_is_reported_only_where_the_guesses_differ():
    a = _sphere()
    b = a.copy()
    b[b[:, 2] < -0.5] *= 1.3                            # the second guess differs at the back only
    result = support_map(a, b, tolerance=0.08)
    labels = result["labels"]
    assert set(labels[a[:, 2] < -0.8]) == {"disputed"}
    assert "disputed" not in set(labels[a[:, 0] > 0.9])
    assert abs(sum(result["fractions"].values()) - 1) < 1e-9


def test_next_view_points_at_what_has_not_been_seen():
    p = _sphere()
    az, _ = next_best_view(p, visible_from(p, view_direction(0, 0)), np.ones(len(p)))
    assert 120 <= az <= 240


def test_the_far_face_of_a_thin_part_is_not_visible_when_normals_are_known():
    xy = np.random.default_rng(1).uniform(-1, 1, size=(5000, 2))
    front = np.c_[xy, np.full(5000, 0.02)]
    back = np.c_[xy, np.full(5000, -0.02)]
    points = np.r_[front, back]
    normals = np.r_[np.tile([0.0, 0.0, 1.0], (5000, 1)), np.tile([0.0, 0.0, -1.0], (5000, 1))]
    seen = visible_from(points, view_direction(0, 0), normals=normals)
    assert seen[:5000].all() and not seen[5000:].any()


def test_a_hidden_point_needs_most_of_the_other_guesses():
    a = _sphere()
    odd = a.copy()
    odd[odd[:, 2] < -0.5] *= 1.3                        # one of three differs at the back
    back = a[:, 2] < -0.8
    result = support_map(a, [a, a, odd], tolerance=0.08)
    assert set(result["labels"][back]) == {"agreed"} and set(result["supporters"][back]) == {2}
    result = support_map(a, [a, odd, odd], tolerance=0.08)
    assert set(result["labels"][back]) == {"disputed"}
