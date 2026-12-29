import hashlib
from rhan.compositional.generator import generate_toy_scenes, combination_ladder


def test_generator_determinism():
    a = generate_toy_scenes(3, None, seed=7, views_per_scene=2)
    b = generate_toy_scenes(3, None, seed=7, views_per_scene=2)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.image.tobytes() == y.image.tobytes()
        assert x.attribute_table == y.attribute_table


def test_different_seeds_differ():
    a = generate_toy_scenes(2, None, seed=1, views_per_scene=1)
    b = generate_toy_scenes(2, None, seed=2, views_per_scene=1)
    assert any(x.image.tobytes() != y.image.tobytes() for x, y in zip(a, b))


def test_combination_ladder():
    lad = combination_ladder(seed=5)
    assert len(lad) == 3
    held = lad.held_out
    for rung in lad:
        assert set(rung["train_allowed"]).isdisjoint(held)
        assert rung["held_out"] == held
    # held-out absent from training scenes check via attribute tables
    allowed = set(lad[0]["train_allowed"])
    scenes = generate_toy_scenes(5, list(allowed), seed=9, views_per_scene=1)
    for sc in scenes:
        for o in sc.objects:
            assert o.attribute_triple() in allowed
