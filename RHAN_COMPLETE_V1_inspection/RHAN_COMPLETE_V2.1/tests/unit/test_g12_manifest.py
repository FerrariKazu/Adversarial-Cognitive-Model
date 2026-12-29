"""WP12b complete experimental manifest, nested 80/40/20 ladder, and toy_reserved_holdout isolation."""
from __future__ import annotations

import json

from rhan.compositional.corpus import build_pilot_corpus
from rhan.compositional.manifest import build_toy_experiment_manifest, validate_toy_experiment_manifest


def _corpus():
    return build_pilot_corpus(seed=7, n_train_groups_per_rung=8, n_eval_groups_per_split=4,
                             image_size=48, views_per_scene=1, n_objects=4)


def test_manifest_is_complete_deterministic_and_uses_explicit_identities():
    corpus = _corpus()
    scenes, plan = corpus.scenes, corpus.plan
    K = 8
    m1 = build_toy_experiment_manifest(scenes, plan, seed=7, train_fractions=(0.8, 0.4, 0.2),
                                       n_train_scenes_per_rung=K)
    m2 = build_toy_experiment_manifest(scenes, plan, seed=7, train_fractions=(0.8, 0.4, 0.2),
                                       n_train_scenes_per_rung=K)
    assert m1 == m2 and m1["manifest_hash"] == m2["manifest_hash"]
    assert m1["provenance"] == "GENERATED"
    assert validate_toy_experiment_manifest(m1, scenes, plan) == []
    assert set(m1) >= {"training", "development", "toy_reserved_holdout", "unused", "manifest_hash"}
    tr = m1["training"]
    assert tr["source"] == "split_plan_train_split"
    assert tr["is_all_training_scenes"] is True and tr["external_training_scenes"] == []
    assert set(tr["scene_ids"]) == set(plan.splits["train"])
    assert len(tr["scene_records"]) == len(tr["scene_ids"])
    assert len(tr["questions"]) == len(tr["question_ids"]) > 0
    for rec in tr["scene_records"]:
        assert set(rec) >= {"scene_id", "group_id", "view_id", "view_identity",
                            "instance_ids", "object_instance_ids", "question_ids"}
        assert rec["view_identity"].startswith(rec["scene_id"] + ":")
        assert all(qid.startswith(rec["scene_id"] + ":") for qid in rec["question_ids"])
        assert rec["object_instance_ids"] and rec["instance_ids"]
    qids = [q["question_id"] for q in tr["questions"]]
    assert len(qids) == len(set(qids)) == len(tr["question_ids"])
    assert all(q["provenance"] == "GENERATED" for q in tr["questions"])
    assert all(q["text"] and q["answer"] in (0, 1) for q in tr["questions"])

    dev = m1["development"]
    assert dev["same_across_rungs"] is True
    assert dev["categories"]["instance_held_out"] == ["dev-instance"]
    assert dev["categories"]["composition_held_out"] == ["dev-comp-easy", "dev-comp-hard"]
    assert dev["categories"]["relation_held_out"] == ["dev-comp-rel"]
    assert set(dev["splits"]) == {"dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance"}
    for name, part in dev["splits"].items():
        assert set(part) >= {"scene_ids", "group_ids", "view_ids", "instance_ids",
                             "object_instance_ids", "question_ids", "scene_records", "questions"}
        assert len(part["scene_records"]) == len(part["scene_ids"])
        assert set(part["scene_ids"]) == set(plan.splits[name])
        assert all(q["provenance"] == "GENERATED" for q in part["questions"])
    assert set(dev["splits"]["dev-instance"]["instance_ids"]) & set(plan.instance_holdout)
    rh = m1["toy_reserved_holdout"]
    assert rh["partition"] == "toy_reserved_holdout"
    assert rh["hash"] == plan.sealed_hash and rh["contents_inspected"] is False
    assert set(rh["scene_ids"]) == {sid for ids in plan.sealed.values() for sid in ids}
    assert "questions" not in rh and "scene_records" not in rh and "instance_ids" not in rh
    assert "sealed" not in json.dumps(rh)

    all_manifest_ids = set(tr["scene_ids"]) | set(dev["scene_ids"]) | set(m1["unused"]["scene_ids"]) | set(rh["scene_ids"])
    assert all_manifest_ids == {s.scene_id for s in scenes}
    assert len(tr["scene_ids"]) + len(dev["scene_ids"]) + len(m1["unused"]["scene_ids"]) + len(rh["scene_ids"]) == len(scenes)
    assert m1["all_scenes_accounted"] is True


def test_manifest_nested_ladder_unit_question_reconciliation_and_shared_dev():
    corpus = _corpus()
    scenes, plan = corpus.scenes, corpus.plan
    K = 8
    m = build_toy_experiment_manifest(scenes, plan, seed=7, train_fractions=(0.8, 0.4, 0.2),
                                     n_train_scenes_per_rung=K)
    tr = m["training"]
    assert m["percent_unit"] == "allowed training combination triples"
    rungs = tr["rungs"]
    assert [r["name"] for r in rungs] == ["rung-80", "rung-40", "rung-20"]
    assert [r["train_fraction"] for r in rungs] == [0.8, 0.4, 0.2]
    scene_counts = [r["n_scenes"] for r in rungs]
    q_counts = [r["n_questions"] for r in rungs]
    assert len(set(scene_counts)) == 1 and len(set(q_counts)) == 1
    assert all(r["unit"] == "allowed training combination triples" for r in rungs)
    # allowed sets strictly nested
    allowed = [{tuple(t) for t in r["train_allowed_combinations"]} for r in rungs]
    assert allowed[2] < allowed[1] < allowed[0]
    # every scene's triples inside allowed and no held-out
    held = {tuple(t) for t in m["held_out"]["combinations"]}
    for r in rungs:
        a = {tuple(t) for t in r["train_allowed_combinations"]}
        assert not (a & held)
        for sid in r["scene_ids"]:
            sc = next(s for s in scenes if s.scene_id == sid)
            for o in sc.objects:
                assert o.attribute_triple() in a
                assert o.attribute_triple() not in held
        # attribute coverage
        vals = set()
        for sid in r["scene_ids"]:
            sc = next(s for s in scenes if s.scene_id == sid)
            for o in sc.objects:
                vals.add(("color", o.color)); vals.add(("shape", o.shape)); vals.add(("material", o.material))
        from rhan.compositional.generator import TOY_COLORS, TOY_SHAPES, TOY_MATERIALS
        assert {("color", c) for c in TOY_COLORS} <= vals
        assert {("shape", s) for s in TOY_SHAPES} <= vals
        assert {("material", m) for m in TOY_MATERIALS} <= vals
    # shared dev
    dev_scene_ids = set(m["development"]["scene_ids"])
    dev_question_ids = set(m["development"]["question_ids"])
    for rung in rungs:
        assert set(rung["eval_scene_ids"]) == dev_scene_ids
        assert set(rung["eval_question_ids"]) == dev_question_ids
    assert validate_toy_experiment_manifest(m, scenes, plan) == []
