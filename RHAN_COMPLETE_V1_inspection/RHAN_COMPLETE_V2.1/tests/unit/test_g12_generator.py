"""WP12b controlled-combination toy generator (generated data only, never evidence)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rhan.compositional.adapters import load_scene_records
from rhan.compositional.fixture import PREDICATES
from rhan.compositional.generator import (TOY_MATERIALS, ToyObject, ToyScene, answer_question,
                                           combination_ladder, encode_question, generate_questions,
                                           generate_toy_scenes, question_vocab, write_toy_scenes)


def test_toy_generator_is_deterministic_and_seed_sensitive():
    a = generate_toy_scenes(4, seed=7, views_per_scene=2, n_objects_range=(4, 4), image_size=64)
    b = generate_toy_scenes(4, seed=7, views_per_scene=2, n_objects_range=(4, 4), image_size=64)
    assert len(a) == 8 == len(b)
    for x, y in zip(a, b):
        assert x.scene_id == y.scene_id and x.group_id == y.group_id and x.view_id == y.view_id
        assert x.image.tobytes() == y.image.tobytes()
        assert x.attribute_table == y.attribute_table
        assert x.relations == y.relations
    c = generate_toy_scenes(4, seed=8, views_per_scene=2, n_objects_range=(4, 4), image_size=64)
    assert any(x.image.tobytes() != y.image.tobytes() for x, y in zip(a, c))


def test_scene_has_image_disjoint_masks_unique_descriptors_and_adapter_relations():
    scenes = generate_toy_scenes(6, seed=3, views_per_scene=2, n_objects_range=(4, 4), image_size=64)
    for sc in scenes:
        assert isinstance(sc, ToyScene) and all(isinstance(o, ToyObject) for o in sc.objects)
        assert sc.image.shape == (64, 64, 3) and sc.image.dtype == np.uint8
        assert len(sc.objects) == 4
        descriptors = [(o.color, o.shape) for o in sc.objects]
        assert len(set(descriptors)) == 4, "descriptors must be unique so questions are unambiguous"
        assert all(o.material in TOY_MATERIALS and o.size in ("small", "large") for o in sc.objects)
        assert set(sc.masks) == {o.id for o in sc.objects}
        for o in sc.objects:
            m = sc.masks[o.id]
            assert m.shape == (64, 64) and m.dtype == bool and m.any()
        total = sum(m.astype(np.int64) for m in sc.masks.values())
        assert int(total.max()) <= 1, "object masks must not overlap"
        fx = sc.to_fixture_scene()
        assert all(r.predicate in PREDICATES for r in fx.relations)
        assert fx.group == sc.group_id and len(fx.objects) == 4
        assert len(sc.attribute_table) == 4
        for row in sc.attribute_table:
            assert {"id", "color", "shape", "material", "size", "bbox", "centroid"} <= set(row)


def test_combination_ladder_is_disjoint_nested_hashed_and_maps_to_scenes():
    lad = combination_ladder(seed=5, train_fractions=(0.8, 0.4, 0.2))
    assert len(lad) == 3
    held = set(lad.held_out)
    assert held and lad["held_out"] == lad.held_out and lad.ladder_hash == lad.hash
    sizes = []
    for rung in lad:
        allowed = set(rung["train_allowed"])
        assert allowed and allowed.isdisjoint(held)
        assert set(rung["held_out"]) == held
        assert rung["hash"] and rung["train_fraction"] == rung["fraction"]
        sizes.append(len(allowed))
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == 3
    for a, b in zip(lad, lad[1:]):
        assert set(b["train_allowed"]) <= set(a["train_allowed"])
    again = combination_ladder(seed=5, train_fractions=(0.8, 0.4, 0.2))
    assert again.hash == lad.hash and [r["hash"] for r in again] == [r["hash"] for r in lad]
    scenes = generate_toy_scenes(6, allowed_combinations=lad[2]["train_allowed"], seed=9,
                                 views_per_scene=1, n_objects_range=(3, 3), image_size=48)
    for sc in scenes:
        assert all(o.attribute_triple() in set(lad[2]["train_allowed"]) for o in sc.objects)


def test_held_out_mix_has_allowed_easy_and_hard_groups_and_rejects_leaks():
    lad = combination_ladder(seed=5)
    held = list(lad.held_out)
    scenes = generate_toy_scenes(20, seed=5, views_per_scene=1, n_objects_range=(4, 4), image_size=48,
                                 held_out_combinations=held)
    per_group = {}
    for sc in scenes:
        per_group.setdefault(sc.group_id, set()).update(o.attribute_triple() for o in sc.objects)
    hits = [len(combos & set(held)) for combos in per_group.values()]
    assert any(h == 0 for h in hits), "expected allowed-only groups"
    assert any(h == 1 for h in hits), "expected one-held-combination groups"
    assert any(h >= 2 for h in hits), "expected two-held-combination groups"
    with pytest.raises(ValueError, match="held-out"):
        generate_toy_scenes(2, allowed_combinations=[held[0]], held_out_combinations=held, seed=1,
                            views_per_scene=1, n_objects_range=(2, 2), image_size=48)


def test_write_toy_scenes_round_trips_through_the_adapter_and_is_labelled_generated(tmp_path):
    scenes = generate_toy_scenes(3, seed=1, views_per_scene=2, n_objects_range=(3, 3), image_size=48)
    out = write_toy_scenes(scenes, tmp_path, split="train")
    assert out.is_file()
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(scenes)
    assert all(r["provenance"] == "GENERATED" for r in lines)
    assert all(r["image_path"] and r["mask_paths"] and r["view_id"] for r in lines)
    assert (tmp_path / lines[0]["image_path"]).is_file()
    for sc, rec in zip(scenes, lines):
        assert set(rec["mask_paths"]) == {o.id for o in sc.objects}
        for rel_path in rec["mask_paths"].values():
            assert (tmp_path / rel_path).is_file()
    loaded = load_scene_records("superclevr", tmp_path, splits=("train",))
    assert [s.scene_id for s in loaded] == [sc.scene_id for sc in scenes]
    assert [s.group for s in loaded] == [sc.group_id for sc in scenes]
    assert all(r.predicate in PREDICATES for s in loaded for r in s.relations)
    assert [o.attribute_triple() for o in loaded[0].objects] == [o.attribute_triple() for o in scenes[0].objects]


def test_questions_are_unambiguous_balanced_analytic_and_deterministic():
    scenes = generate_toy_scenes(12, seed=2, views_per_scene=1, n_objects_range=(4, 4), image_size=48)
    vocab = set(question_vocab())
    assert len(question_vocab()) == 18
    all_q = []
    for sc in scenes:
        qs = generate_questions(sc)
        assert len(qs) >= 2
        assert qs == generate_questions(sc)
        for text, ans in qs:
            assert ans in (0, 1)
            assert answer_question(sc, text) == ans
            content = set(text.split()) - {"is", "the"}
            assert content <= vocab, (text, content - vocab)
        all_q.extend(qs)
    answers = [a for _, a in all_q]
    assert 0 < sum(answers) < len(answers), "both classes must be present"
    kinds = {t.split()[0] for t, _ in all_q}
    assert {"attribute", "relation"} <= kinds
    vecs = {tuple(encode_question(t)) for t, _ in all_q[:8]}
    assert len(vecs) > 1 and encode_question("attribute is the red cube shiny").shape == (18,)
    with pytest.raises(ValueError):
        answer_question(scenes[0], "attribute is the nope cube shiny")
    with pytest.raises(ValueError):
        answer_question(scenes[0], "relation is the red cube there the blue sphere")
    with pytest.raises(ValueError):
        answer_question(scenes[0], "")


def test_new_wp12b_objects_are_exported_from_the_package():
    from rhan.compositional import (ARM_NAMES, build_arm, combination_ladder as cl, generate_toy_scenes as gts,
                                    extract_image_features, StubBackbone, ToyScene as TS)
    assert len(ARM_NAMES) == 7 and callable(build_arm) and callable(cl) and callable(gts)
    assert callable(extract_image_features) and TS is ToyScene and StubBackbone is not None
