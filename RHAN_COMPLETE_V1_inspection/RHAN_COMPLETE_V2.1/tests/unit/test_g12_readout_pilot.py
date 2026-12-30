"""G12 v3: ordered questions, held relations kept out of training, no leftovers, honest health check."""
import numpy as np
import pytest

from rhan.compositional import readout_pilot as rp
from rhan.compositional.generator import (TOY_COLORS, TOY_SHAPES, answer_question, combination_ladder,
                                          generate_toy_scenes)


def test_word_order_is_kept():
    a = rp.encode_ordered("relation is the red cube left_of the blue sphere")
    b = rp.encode_ordered("relation is the blue sphere left_of the red cube")
    assert sorted(a) == sorted(b) and not np.array_equal(a, b)
    with pytest.raises(KeyError):
        rp.encode_ordered("attribute is the pink cube matte")


def test_training_questions_are_labelled_correctly_and_skip_held_relations():
    scene = generate_toy_scenes(1, seed=3, image_size=56, views_per_scene=1, n_objects_range=(4, 4))[0]
    a, b = scene.objects[0], scene.objects[1]
    held = {(a.attribute_triple(), p, b.attribute_triple()) for p in rp.RELATION_TOKENS}
    qs = rp.sample_questions(scene, 16, 7, held)
    assert len(qs) >= 12
    for text, label in qs:
        assert answer_question(scene, text) == label
        assert not (text.startswith("relation") and f"is the {a.color} {a.shape} " in text
                    and text.endswith(f"the {b.color} {b.shape}"))


def test_tiny_run_covers_every_arm_and_reports_blocked(tmp_path):
    cfg = rp.ReadoutPilotConfig(train_scenes_per_rung=24, val_scenes=8, eval_groups_per_split=4, image_size=56,
                                chunk_scenes=16, backbone_dim=16, d_model=16, layers=1, heads=2, steps=4,
                                batch_size=8, eval_every=2, decoder_scenes=8, decoder_steps=2,
                                codebook_tokens=64, kmeans_clusters=4, bootstrap=20, work_dir=str(tmp_path))
    out = tmp_path / "r.json"
    payload = rp.run_readout_pilot(cfg, out=str(out), log=lambda m: None)
    assert payload["complete"] and out.exists()
    assert payload["counts_as_evidence"] is False and payload["gate_status"] == "BLOCKED"
    assert [r["name"] for r in payload["rungs"]] == ["rung-80", "rung-40", "rung-20"]
    for rung in payload["rungs"]:
        assert set(rung["arms"]) == set(rp.ARMS)
        assert set(rung["arms"]["dense_xattn"]["metrics"]) == {*rp.DEV_SPLITS, "dev-seen"}
    assert not list(tmp_path.glob("g12v3-*"))          # feature files are removed


def _arm(attr, rel):
    return {"metrics": {"dev-in": {"attribute": {"ci_low": attr, "majority": 0.5},
                                   "relation": {"ci_low": rel, "majority": 0.5}}}}


def test_health_needs_both_question_types_not_only_attributes():
    useless = [{"arms": {"oracle_tokens": _arm(0.9, 0.9), "maskpool_gt": _arm(0.9, 0.49),
                         "dense_xattn": _arm(0.8, 0.49)}}]
    assert rp.health(useless) == {"oracle_tokens_learn": True, "maskpool_gt_learns": False,
                                  "every_image_arm_learns": False}
    good = [{"arms": {"oracle_tokens": _arm(0.9, 0.9), "maskpool_gt": _arm(0.9, 0.9)}}]
    assert all(rp.health(good).values())


def test_health_reports_controls_that_were_not_run_as_none():
    assert rp.health([{"arms": {"maskpool_gt": _arm(0.9, 0.9)}}])["oracle_tokens_learn"] is None
    assert set(rp.health([]).values()) == {None}


def test_paired_ladder_gives_every_training_pair_both_materials():
    for seed in range(20):
        ladder = combination_ladder(seed=seed, pair_materials=True)
        held = {(c, s) for c, s, _ in ladder.held_out}
        previous = None
        for rung in ladder:
            allowed = set(rung["train_allowed"])
            pairs = {(c, s) for c, s, _ in allowed}
            assert len(allowed) == 2 * len(pairs) and not pairs & held
            assert {c for c, _ in pairs} == set(TOY_COLORS) and {s for _, s in pairs} == set(TOY_SHAPES)
            assert previous is None or allowed <= previous
            previous = allowed
        assert len(ladder.held_out) == 2 * len(held)


def test_default_ladder_is_unchanged():
    assert [len(r["train_allowed"]) for r in combination_ladder(seed=7)] == [30, 15, 8]
    assert combination_ladder(seed=7).hash == combination_ladder(seed=7, pair_materials=False).hash


def test_relation_warmup_withholds_relation_questions_at_first():
    kinds = np.array([0, 1, 2, 1])
    rng = np.random.default_rng(0)
    early = rp.draw_batch(rng, kinds, 64, step=1, steps=100, relation_warmup=0.25)
    late = rp.draw_batch(rng, kinds, 64, step=26, steps=100, relation_warmup=0.25)
    assert not (kinds[early] == 1).any() and (kinds[late] == 1).any()


def test_flat_schedule_holds_the_peak_then_decays():
    f = rp.flat_schedule(100)
    assert f(0) < f(5) < 1.0 and f(10) == f(70) == 1.0 and f(99) < 0.1


def test_position_questions_are_off_unless_asked_and_match_the_scene():
    scene = generate_toy_scenes(1, seed=3, image_size=56, views_per_scene=1, n_objects_range=(4, 4))[0]
    assert not any(t.startswith("position") for t, _ in rp.sample_questions(scene, 16, 7, set()))
    extra = [(t, y) for t, y in rp.sample_questions(scene, 16, 7, set(), positions=16) if t.startswith("position")]
    assert extra
    for text, label in extra:
        _, _, _, color, shape, side = text.split()
        (o,) = [o for o in scene.objects if (o.color, o.shape) == (color, shape)]
        assert label == int({"left_of": o.x < 0, "right_of": o.x > 0, "above": o.y > 0, "below": o.y < 0}[side])
        rp.encode_ordered(text)


def test_dev_seen_keeps_only_scenes_the_rung_trained_on():
    scenes = generate_toy_scenes(20, seed=5, image_size=56, views_per_scene=1, n_objects_range=(2, 2))
    allowed = {o.attribute_triple() for s in scenes[:3] for o in s.objects}
    kept = rp.seen_scenes(scenes, allowed)
    assert kept and all(o.attribute_triple() in allowed for s in kept for o in s.objects)
    assert len(kept) < len(scenes)


def test_health_reads_dev_seen_when_it_is_there():
    arm = _arm(0.9, 0.49)
    arm["metrics"]["dev-seen"] = _arm(0.9, 0.9)["metrics"]["dev-in"]
    assert rp.health([{"arms": {"maskpool_gt": arm}}])["maskpool_gt_learns"] is True
