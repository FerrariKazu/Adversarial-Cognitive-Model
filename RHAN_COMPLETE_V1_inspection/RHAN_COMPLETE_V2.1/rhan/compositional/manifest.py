"""Complete, deterministic experimental manifest for the G12 toy-image pilot (WP12b).

The manifest is the single source of truth for which GENERATED toy scenes are
allowed to train or evaluate any arm.  It covers:

* the complete training corpus (the split plan's ``train`` split; no external
  or unused training scenes),
* nested 80/40/20 training rungs defined over training base groups,
* every development partition (in, composition-easy, composition-hard,
  relation-held-out, instance-held-out) with the same scenes/questions for
  every rung,
* explicit scene, group, view, object-instance and question identities,
* the opaque ``toy_reserved_holdout`` reservation (IDs and hash only).

The manifest contains GENERATED content only.  It must never enter the
evidence ledger and it is not evidence about real images.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.hashing import sha256_obj
from .generator import (PROVENANCE_LABEL, TOY_COLORS, TOY_MATERIALS, TOY_SHAPES, ToyScene,
                        combination_ladder, generate_questions, toy_scene_to_fixture)
from .splits import SplitPlan, validate_split_plan

DEV_SPLIT_NAMES = ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance")
SCHEMA = "toy-experiment-manifest/1"
PERCENT_UNIT = "allowed training combination triples"
PERCENT_UNIT_DEFINITION = (
    "Each rung fraction selects a nested set of (color, shape, material) training triples from "
    "generator.combination_ladder; a rung trains only on scenes whose triples are all in that rung's "
    "train_allowed set, with the same number of training scenes and questions at every rung."
)


def _view_identity(scene: ToyScene) -> str:
    return f"{scene.scene_id}:{scene.view_id}"


def _object_instance_ids(scene: ToyScene) -> List[str]:
    return [f"{scene.scene_id}:{obj.id}" for obj in scene.objects]


def _question_records(scene: ToyScene) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i, (text, answer) in enumerate(generate_questions(scene)):
        tokens = str(text).strip().lower().split()
        records.append({
            "question_id": f"{scene.scene_id}:q{i:04d}",
            "scene_id": scene.scene_id,
            "group_id": scene.group_id,
            "view_id": scene.view_id,
            "question_type": tokens[0] if tokens else "unknown",
            "text": str(text),
            "answer": int(answer),
            "provenance": PROVENANCE_LABEL,
        })
    return records


def _scene_record(scene: ToyScene, *, role: str, split: str,
                  questions: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    qs = list(questions) if questions is not None else _question_records(scene)
    return {
        "scene_id": scene.scene_id,
        "group_id": scene.group_id,
        "view_id": scene.view_id,
        "view_identity": _view_identity(scene),
        "instance_ids": list(scene.instance_ids),
        "object_instance_ids": _object_instance_ids(scene),
        "question_ids": [q["question_id"] for q in qs],
        "role": role,
        "split": split,
        "provenance": PROVENANCE_LABEL,
    }


def _unique_sorted(values: Sequence[str]) -> List[str]:
    return sorted(set(str(v) for v in values))


def _ordered_training_groups(train_groups: Sequence[str], seed: int) -> List[str]:
    def rank(group: str) -> str:
        return hashlib.sha256(f"{int(seed)}:{group}".encode("utf-8")).hexdigest()
    return sorted(set(str(g) for g in train_groups), key=lambda g: (rank(g), g))


def _partition_payload(scenes: Sequence[ToyScene], scene_ids: Sequence[str], *,
                       role: str, split: str) -> Dict[str, Any]:
    by_id = {s.scene_id: s for s in scenes}
    members = [by_id[sid] for sid in sorted(scene_ids)]
    records: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []
    for sc in members:
        qs = _question_records(sc)
        records.append(_scene_record(sc, role=role, split=split, questions=qs))
        questions.extend(qs)
    return {
        "split": split,
        "role": role,
        "provenance": PROVENANCE_LABEL,
        "scene_ids": [r["scene_id"] for r in records],
        "group_ids": _unique_sorted([r["group_id"] for r in records]),
        "view_ids": _unique_sorted([r["view_id"] for r in records]),
        "view_identities": _unique_sorted([r["view_identity"] for r in records]),
        "instance_ids": _unique_sorted([i for r in records for i in r["instance_ids"]]),
        "object_instance_ids": _unique_sorted([i for r in records for i in r["object_instance_ids"]]),
        "question_ids": [q["question_id"] for q in questions],
        "question_types": _unique_sorted([q["question_type"] for q in questions]),
        "questions": questions,
        "scene_records": records,
        "n_scenes": len(records),
        "n_groups": len({r["group_id"] for r in records}),
        "n_views": len(records),
        "n_questions": len(questions),
    }


def _rel_list(relations: Sequence[Any]) -> List[list]:
    out = []
    for rel in relations:
        a, predicate, b = rel
        out.append([list(a), str(predicate), list(b)])
    return out


def _scene_tokens(scene: ToyScene) -> set:
    out: set = set()
    for o in scene.objects:
        out.add(("color", o.color))
        out.add(("shape", o.shape))
        out.add(("material", o.material))
    return out


def _required_attribute_tokens() -> set:
    return ({("color", c) for c in TOY_COLORS} | {("shape", s) for s in TOY_SHAPES}
            | {("material", m) for m in TOY_MATERIALS})


def _choose_rung_scenes(eligible: Sequence[ToyScene], k: int, *, seed: int, rung_name: str,
                        allowed: set, previous_allowed: Optional[set],
                        questions_by_scene: Dict[str, List[Dict[str, Any]]]) -> List[ToyScene]:
    """Deterministically choose exactly ``k`` scenes for one rung, fail-closed."""
    if len(eligible) < k:
        raise ValueError(f"{rung_name}: only {len(eligible)} eligible training scenes, need {k}")

    def rank(sc: ToyScene, tag: str) -> str:
        return hashlib.sha256(f"{int(seed)}:{tag}:{rung_name}:{sc.scene_id}".encode("utf-8")).hexdigest()

    ranked = sorted(eligible, key=lambda sc: (rank(sc, "rung"), sc.scene_id))
    selected: List[ToyScene] = []
    selected_ids: set = set()
    if previous_allowed is not None:
        new_eligible = [sc for sc in ranked
                        if not all(o.attribute_triple() in previous_allowed for o in sc.objects)]
        if not new_eligible:
            raise ValueError(f"{rung_name}: no training scene uses a combination newly allowed over the smaller rung")
        new_count = min(max(1, k // 10), k)
        for sc in new_eligible[:new_count]:
            if sc.scene_id not in selected_ids:
                selected.append(sc)
                selected_ids.add(sc.scene_id)
    covered: set = set()
    for sc in selected:
        covered |= _scene_tokens(sc)
    required = _required_attribute_tokens()
    for sc in ranked:
        if covered >= required:
            break
        if sc.scene_id in selected_ids:
            continue
        if _scene_tokens(sc) - covered:
            if len(selected) >= k:
                raise ValueError(f"{rung_name}: cannot cover every attribute value inside {k} training scenes")
            selected.append(sc)
            selected_ids.add(sc.scene_id)
            covered |= _scene_tokens(sc)
    if covered < required:
        raise ValueError(f"{rung_name}: training scenes cannot cover attribute values {sorted(required - covered)[:3]}")
    for sc in ranked:
        if len(selected) >= k:
            break
        if sc.scene_id not in selected_ids:
            selected.append(sc)
            selected_ids.add(sc.scene_id)
    if len(selected) != k:
        raise ValueError(f"{rung_name}: could not select exactly {k} scenes")
    if not all(all(o.attribute_triple() in allowed for o in sc.objects) for sc in selected):
        raise ValueError(f"{rung_name}: selected scene uses a combination outside the rung allowed set")
    return sorted(selected, key=lambda sc: sc.scene_id)


def build_toy_experiment_manifest(scenes: Sequence[ToyScene], plan: SplitPlan, *,
                                  seed: int = 7,
                                  train_fractions: Sequence[float] = (0.8, 0.4, 0.2),
                                  holdout_fraction: float = 0.2,
                                  n_train_scenes_per_rung: Optional[int] = None) -> Dict[str, Any]:
    """Build the complete deterministic manifest for generated toy scenes and a split plan.

    ``plan.splits["train"]`` is the complete training corpus.  Rungs use the
    combination-fraction ladder from ``combination_ladder``: a rung trains only
    on scenes whose triples are all in its nested ``train_allowed`` set, and all
    rungs use the same number of training scenes and questions.  Development
    partitions and their questions are shared across rungs.  Reserved holdout
    scene IDs are included as an opaque hash-checked entry (no contents/questions).
    """
    if not scenes:
        raise ValueError("at least one scene is required")
    by_id: Dict[str, ToyScene] = {}
    for sc in scenes:
        if sc.scene_id in by_id:
            raise ValueError(f"duplicate scene id: {sc.scene_id}")
        by_id[sc.scene_id] = sc
    fixtures = toy_scene_to_fixture(list(scenes))
    plan_problems = validate_split_plan(plan, fixtures)
    if plan_problems:
        raise ValueError(f"split plan is invalid: {plan_problems[:5]}")

    fractions = [float(f) for f in train_fractions]
    if not fractions:
        raise ValueError("train_fractions must not be empty")
    for f in fractions:
        if not 0.0 < f <= 1.0:
            raise ValueError("train_fractions must be in (0, 1]")
    ladder = combination_ladder(seed=int(seed), train_fractions=tuple(fractions),
                                holdout_fraction=float(holdout_fraction))
    if set(ladder.held_out) != set(plan.held_out_combinations):
        raise ValueError("combination ladder held-out set does not match the split plan")

    train_ids = sorted(plan.splits.get("train", ()))
    train_scenes = [by_id[sid] for sid in train_ids]
    train_group_ids = _unique_sorted([sc.group_id for sc in train_scenes])
    train_questions: List[Dict[str, Any]] = []
    train_records: List[Dict[str, Any]] = []
    question_by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for sc in train_scenes:
        qs = _question_records(sc)
        question_by_scene[sc.scene_id] = qs
        train_questions.extend(qs)
        train_records.append(_scene_record(sc, role="training", split="train", questions=qs))
    train_payload: Dict[str, Any] = {
        "source": "split_plan_train_split",
        "is_all_training_scenes": True,
        "external_training_scenes": [],
        "provenance": PROVENANCE_LABEL,
        "scene_ids": train_ids,
        "group_ids": train_group_ids,
        "view_ids": _unique_sorted([sc.view_id for sc in train_scenes]),
        "view_identities": _unique_sorted([_view_identity(sc) for sc in train_scenes]),
        "instance_ids": _unique_sorted([i for sc in train_scenes for i in sc.instance_ids]),
        "object_instance_ids": _unique_sorted([i for sc in train_scenes for i in _object_instance_ids(sc)]),
        "question_ids": [q["question_id"] for q in train_questions],
        "questions": train_questions,
        "scene_records": train_records,
        "n_groups": len(train_group_ids),
        "n_scenes": len(train_scenes),
        "n_views": len(train_scenes),
        "n_questions": len(train_questions),
    }

    dev_parts: Dict[str, Dict[str, Any]] = {}
    for name in DEV_SPLIT_NAMES:
        dev_parts[name] = _partition_payload(scenes, plan.splits.get(name, ()), role="development", split=name)
    dev_scene_ids = _unique_sorted([sid for part in dev_parts.values() for sid in part["scene_ids"]])
    dev_question_ids = _unique_sorted([qid for part in dev_parts.values() for qid in part["question_ids"]])
    dev_records = [rec for part in dev_parts.values() for rec in part["scene_records"]]
    dev_payload: Dict[str, Any] = {
        "provenance": PROVENANCE_LABEL,
        "same_across_rungs": True,
        "categories": {
            "instance_held_out": ["dev-instance"],
            "composition_held_out": ["dev-comp-easy", "dev-comp-hard"],
            "relation_held_out": ["dev-comp-rel"],
            "in_distribution": ["dev-in"],
        },
        "splits": dev_parts,
        "scene_ids": dev_scene_ids,
        "group_ids": _unique_sorted([r["group_id"] for r in dev_records]),
        "view_ids": _unique_sorted([r["view_id"] for r in dev_records]),
        "instance_ids": _unique_sorted([i for part in dev_parts.values() for i in part["instance_ids"]]),
        "object_instance_ids": _unique_sorted([i for part in dev_parts.values() for i in part["object_instance_ids"]]),
        "question_ids": dev_question_ids,
        "scene_records": dev_records,
        "questions": [q for part in dev_parts.values() for q in part["questions"]],
        "n_scenes": len(dev_scene_ids),
        "n_questions": len(dev_question_ids),
    }

    rung_eligibles: List[List[ToyScene]] = []
    for rung_def in ladder:
        allowed = set(rung_def["train_allowed"])
        rung_eligibles.append([sc for sc in train_scenes
                               if all(o.attribute_triple() in allowed for o in sc.objects)])
    if n_train_scenes_per_rung is None:
        k_target = min((len(v) for v in rung_eligibles), default=0)
    else:
        k_target = int(n_train_scenes_per_rung)
    if k_target < 1:
        raise ValueError("no training scene satisfies the smallest rung's combination allowed set")
    fraction_names = [f"rung-{int(round(float(f) * 100))}" for f in fractions]

    rungs: List[Dict[str, Any]] = []
    for idx, (rung_def, rung_name, eligible) in enumerate(zip(ladder, fraction_names, rung_eligibles)):
        allowed = set(rung_def["train_allowed"])
        smaller_allowed = set(ladder[idx + 1]["train_allowed"]) if idx + 1 < len(ladder) else None
        chosen_scenes = _choose_rung_scenes(
            eligible, k_target, seed=seed, rung_name=rung_name, allowed=allowed,
            previous_allowed=smaller_allowed, questions_by_scene=question_by_scene)
        chosen_scene_ids = sorted(sc.scene_id for sc in chosen_scenes)
        chosen_questions = [q for sc in chosen_scenes for q in question_by_scene[sc.scene_id]]
        new_allowed = sorted(allowed if smaller_allowed is None else (allowed - smaller_allowed))
        rung_payload: Dict[str, Any] = {
            "name": rung_name,
            "train_fraction": float(rung_def["train_fraction"]),
            "unit": PERCENT_UNIT,
            "subset_of_full_training": True,
            "provenance": PROVENANCE_LABEL,
            "train_allowed": [list(t) for t in sorted(allowed)],
            "train_allowed_combinations": [list(t) for t in sorted(allowed)],
            "n_allowed_combinations": len(allowed),
            "allowed_combinations_hash": sha256_obj([list(t) for t in sorted(allowed)]),
            "new_combinations_vs_smaller_rung": [list(t) for t in new_allowed],
            "n_groups": len({sc.group_id for sc in chosen_scenes}),
            "n_scenes": len(chosen_scenes),
            "n_views": len(chosen_scenes),
            "n_questions": len(chosen_questions),
            "group_ids": _unique_sorted([sc.group_id for sc in chosen_scenes]),
            "scene_ids": chosen_scene_ids,
            "view_ids": _unique_sorted([by_id[sid].view_id for sid in chosen_scene_ids]),
            "instance_ids": _unique_sorted([i for sid in chosen_scene_ids for i in by_id[sid].instance_ids]),
            "object_instance_ids": _unique_sorted(
                [i for sid in chosen_scene_ids for i in _object_instance_ids(by_id[sid])]),
            "question_ids": [q["question_id"] for q in chosen_questions],
            "questions": chosen_questions,
            "eval_scene_ids": list(dev_scene_ids),
            "eval_question_ids": list(dev_question_ids),
            "same_eval_scenes_and_questions": True,
            "equal_scene_and_question_counts": True,
        }
        rungs.append(rung_payload)
    if len({r["n_scenes"] for r in rungs}) != 1 or len({r["n_questions"] for r in rungs}) != 1:
        raise ValueError("every rung must have the same number of training scenes and questions")
    train_payload["rungs"] = rungs
    train_payload["percent_unit"] = PERCENT_UNIT
    train_payload["percent_unit_definition"] = PERCENT_UNIT_DEFINITION
    train_payload["n_rungs"] = len(rungs)
    train_payload["n_train_scenes_per_rung"] = int(k_target)
    train_payload["holdout_fraction"] = float(holdout_fraction)

    reserved_scene_ids = sorted({sid for ids in plan.sealed.values() for sid in ids})
    reserved_payload = {
        "partition": "toy_reserved_holdout",
        "hash": plan.sealed_hash,
        "contents_inspected": False,
        "scene_ids": reserved_scene_ids,
    }
    unused_ids = sorted(plan.unused)
    unused_payload = {
        "provenance": PROVENANCE_LABEL,
        "scene_ids": unused_ids,
        "n_scenes": len(unused_ids),
        "questions": [],
    }
    unused_records = [_scene_record(by_id[sid], role="unused", split="unused") for sid in unused_ids]

    all_reserved = set(reserved_scene_ids)
    all_accounted = sorted(set(train_ids) | set(dev_scene_ids) | set(unused_ids) | all_reserved)
    all_scene_ids = sorted(by_id.keys())
    accounted_ok = (all_accounted == all_scene_ids and
                    len(train_ids) + len(dev_scene_ids) + len(unused_ids) + len(reserved_scene_ids) == len(scenes))
    top_records = list(train_records) + list(dev_records) + unused_records

    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "provenance": PROVENANCE_LABEL,
        "generated_only_not_evidence": True,
        "seed": int(seed),
        "train_fractions": fractions,
        "holdout_fraction": float(holdout_fraction),
        "n_train_scenes_per_rung": int(k_target),
        "combination_ladder_hash": ladder.hash,
        "percent_unit": PERCENT_UNIT,
        "percent_unit_definition": PERCENT_UNIT_DEFINITION,
        "identity_schema": {
            "scene": "scene_id (unique generated view id)",
            "group": "group_id (base scene group; views stay together)",
            "view": "scene_id:view_id",
            "instance": "scene instance_ids + per-object scene_id:object_id identities",
            "question": "scene_id:qNNNN linked to scene/group/view/type/text/answer",
        },
        "training": train_payload,
        "development": dev_payload,
        "held_out": {
            "combinations": [list(t) for t in plan.held_out_combinations],
            "combinations_hash": plan.held_out_combinations_hash,
            "relations": _rel_list(plan.held_out_relations),
            "relations_hash": plan.held_out_relations_hash,
            "instance_ids": list(plan.instance_holdout),
        },
        "toy_reserved_holdout": reserved_payload,
        "unused": unused_payload,
        "scene_records": top_records,
        "scene_count": len(scenes),
        "split_sizes": {
            "train": len(train_ids),
            **{name: len(dev_parts[name]["scene_ids"]) for name in DEV_SPLIT_NAMES},
            "unused": len(unused_ids),
            "toy_reserved_holdout": len(reserved_scene_ids),
        },
        "all_scenes_accounted": bool(accounted_ok),
        "split_plan_hash": plan.split_manifest_hash,
        "toy_reserved_holdout_hash": plan.sealed_hash,
    }
    manifest["manifest_hash"] = sha256_obj(manifest)
    return manifest


def validate_toy_experiment_manifest(manifest: Dict[str, Any], scenes: Sequence[ToyScene],
                                     plan: SplitPlan) -> List[str]:
    """Return a list of problems (empty means valid); executes real checks."""
    problems: List[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a dict"]
    by_id = {s.scene_id: s for s in scenes}
    try:
        expected = build_toy_experiment_manifest(
            scenes, plan, seed=int(manifest.get("seed", 7)),
            train_fractions=manifest.get("train_fractions", (0.8, 0.4, 0.2)),
            holdout_fraction=float(manifest.get("holdout_fraction", 0.2)),
            n_train_scenes_per_rung=manifest.get("n_train_scenes_per_rung"))
    except Exception as exc:
        return [f"manifest cannot be rebuilt from scenes/plan: {exc}"]
    if manifest.get("provenance") != PROVENANCE_LABEL:
        problems.append("manifest provenance must be GENERATED")
    if manifest.get("schema") != SCHEMA:
        problems.append("unexpected manifest schema")
    if manifest.get("manifest_hash") != expected["manifest_hash"]:
        problems.append("manifest_hash does not match the manifest content")
    if manifest.get("toy_reserved_holdout", {}).get("hash") != plan.sealed_hash:
        problems.append("toy_reserved_holdout hash does not match plan reservation hash")
    rh = manifest.get("toy_reserved_holdout", {})
    if rh.get("partition") != "toy_reserved_holdout":
        problems.append("reserved partition must be named toy_reserved_holdout")
    if rh.get("contents_inspected") is not False:
        problems.append("toy_reserved_holdout must not be inspected")
    if "sealed" in json.dumps(rh):
        problems.append("toy_reserved_holdout must not use the old sealed name")
    reserved_ids = {sid for ids in plan.sealed.values() for sid in ids}
    if set(rh.get("scene_ids", [])) != reserved_ids:
        problems.append("toy_reserved_holdout ids do not match plan reservation")
    for forbidden in ("questions", "scene_records", "instance_ids", "object_instance_ids"):
        if forbidden in rh:
            problems.append(f"toy_reserved_holdout must not include {forbidden}")
    tr = manifest.get("training", {})
    if tr.get("source") != "split_plan_train_split" or tr.get("is_all_training_scenes") is not True:
        problems.append("training must be the complete split-plan train split")
    if tr.get("external_training_scenes") != []:
        problems.append("external training scenes are not allowed")
    if set(tr.get("scene_ids", [])) != set(plan.splits.get("train", ())):
        problems.append("training scene ids do not match plan train split")
    dev = manifest.get("development", {})
    if dev.get("same_across_rungs") is not True:
        problems.append("development scenes/questions must be shared across rungs")
    if set(dev.get("scene_ids", [])) != set(sid for name in DEV_SPLIT_NAMES for sid in plan.splits.get(name, ())):
        problems.append("development scene ids do not cover all development splits")
    for name in DEV_SPLIT_NAMES:
        part = dev.get("splits", {}).get(name, {})
        if set(part.get("scene_ids", [])) != set(plan.splits.get(name, ())):
            problems.append(f"{name}: scene ids do not match plan")
    dev_scene_ids = set(dev.get("scene_ids", []))
    dev_qids = set(dev.get("question_ids", []))
    rungs = tr.get("rungs", [])
    fractions = [float(f) for f in manifest.get("train_fractions", (0.8, 0.4, 0.2))]
    expected_names = [f"rung-{int(round(f * 100))}" for f in fractions]
    names = [r.get("name") for r in rungs]
    if names != expected_names:
        problems.append(f"unexpected rung names: {names}")
    try:
        ladder = combination_ladder(seed=int(manifest.get("seed", 7)), train_fractions=tuple(fractions),
                                    holdout_fraction=float(manifest.get("holdout_fraction", 0.2)))
        ladder_allowed = {f"rung-{int(round(float(r['train_fraction']) * 100))}": set(r["train_allowed"])
                          for r in ladder}
    except Exception as exc:  # noqa: BLE001
        ladder_allowed = {}
        problems.append(f"cannot rebuild combination ladder: {exc}")
    held_combos = {tuple(t) for t in plan.held_out_combinations}
    prev_allowed: Optional[set] = None
    rung_sizes: List[Tuple[str, int, int]] = []
    for rung in rungs:
        name = rung.get("name")
        groups = set(rung.get("group_ids", []))
        scene_ids = set(rung.get("scene_ids", []))
        qids = set(rung.get("question_ids", []))
        allowed_list = rung.get("train_allowed_combinations", rung.get("train_allowed", []))
        allowed = {tuple(t) for t in allowed_list}
        if rung.get("unit") != PERCENT_UNIT:
            problems.append(f"{name}: wrong percentage unit")
        if rung.get("subset_of_full_training") is not True:
            problems.append(f"{name}: must be a subset of full training")
        if not groups <= set(tr.get("group_ids", [])):
            problems.append(f"{name}: groups outside training")
        if not scene_ids <= set(tr.get("scene_ids", [])):
            problems.append(f"{name}: scenes outside training")
        if not qids <= set(tr.get("question_ids", [])):
            problems.append(f"{name}: questions outside training")
        if rung.get("n_groups") != len(groups) or rung.get("n_scenes") != len(scene_ids) or rung.get("n_questions") != len(qids):
            problems.append(f"{name}: count mismatch")
        if set(rung.get("eval_scene_ids", [])) != dev_scene_ids:
            problems.append(f"{name}: evaluation scenes differ from development")
        if set(rung.get("eval_question_ids", [])) != dev_qids:
            problems.append(f"{name}: evaluation questions differ from development")
        if name in ladder_allowed and allowed != ladder_allowed[name]:
            problems.append(f"{name}: allowed combinations do not match combination_ladder")
        if held_combos & allowed:
            problems.append(f"{name}: allowed combinations include a held-out combination")
        if prev_allowed is not None:
            if not (allowed <= prev_allowed and len(allowed) < len(prev_allowed)):
                problems.append(f"{name}: allowed combination sets are not strictly nested")
        new_vs = rung.get("new_combinations_vs_smaller_rung")
        if new_vs is None:
            problems.append(f"{name}: missing new_combinations_vs_smaller_rung")
        else:
            new_set = {tuple(t) for t in new_vs}
            smaller_name = expected_names[expected_names.index(name) + 1] if (name in expected_names and expected_names.index(name) + 1 < len(expected_names)) else None
            smaller_allowed = ladder_allowed.get(smaller_name) if smaller_name is not None else None
            expected_new = allowed if smaller_allowed is None else (allowed - smaller_allowed)
            if new_set != expected_new:
                problems.append(f"{name}: new combinations do not match the smaller rung difference")
        if rung.get("n_allowed_combinations") != len(allowed):
            problems.append(f"{name}: n_allowed_combinations mismatch")
        rung_values: set = set()
        for sid in scene_ids:
            sc = by_id.get(sid)
            if sc is None:
                problems.append(f"{name}: unknown scene id {sid}")
                continue
            for obj in sc.objects:
                triple = obj.attribute_triple()
                if triple in held_combos:
                    problems.append(f"{name}: scene {sid} contains a held-out combination")
                if triple not in allowed:
                    problems.append(f"{name}: scene {sid} contains a combination outside the rung allowed set")
                rung_values.add(("color", obj.color))
                rung_values.add(("shape", obj.shape))
                rung_values.add(("material", obj.material))
        missing = _required_attribute_tokens() - rung_values
        if missing:
            problems.append(f"{name}: training scenes miss attribute values {sorted(missing)[:3]}")
        rung_sizes.append((str(name), int(rung.get("n_scenes", -1)), int(rung.get("n_questions", -1))))
        prev_allowed = allowed
    if rung_sizes and (len({s for _, s, _ in rung_sizes}) != 1 or len({q for _, _, q in rung_sizes}) != 1):
        problems.append("rungs must have equal training scene counts and equal question counts")
    definition = str(manifest.get("percent_unit_definition", "")).lower()
    if "combination" not in definition or "train_allowed" not in definition:
        problems.append("percentage unit definition must describe the combination-fraction train_allowed ladder")
    if manifest.get("percent_unit") != PERCENT_UNIT:
        problems.append("percentage unit must be allowed training combination triples")
    unused_ids = set(manifest.get("unused", {}).get("scene_ids", []))
    accounted = set(tr.get("scene_ids", [])) | dev_scene_ids | unused_ids | reserved_ids
    if accounted != set(by_id.keys()):
        problems.append("manifest does not account for exactly all generated scenes")
    if manifest.get("all_scenes_accounted") is not True:
        problems.append("all_scenes_accounted must be true")
    if unused_ids & (set(tr.get("scene_ids", [])) | dev_scene_ids | reserved_ids):
        problems.append("unused scenes overlap training/development/reserved")
    # Explicit identity and provenance checks on every visible scene record/question.
    all_qids: List[str] = []
    for rec in list(tr.get("scene_records", [])) + list(dev.get("scene_records", [])):
        sid = rec.get("scene_id")
        if sid not in by_id:
            problems.append(f"scene record for unknown scene {sid}")
            continue
        if not str(rec.get("view_identity", "")).startswith(str(sid) + ":"):
            problems.append(f"{sid}: view_identity must start with scene id")
        if rec.get("group_id") != by_id[sid].group_id or rec.get("view_id") != by_id[sid].view_id:
            problems.append(f"{sid}: scene record group/view mismatch")
        if not rec.get("instance_ids") or not rec.get("object_instance_ids"):
            problems.append(f"{sid}: missing instance identities")
        if not all(str(qid).startswith(str(sid) + ":") for qid in rec.get("question_ids", [])):
            problems.append(f"{sid}: question ids must start with scene id")
    for section in [tr] + [dev["splits"][name] for name in DEV_SPLIT_NAMES if name in dev.get("splits", {})]:
        for q in section.get("questions", []):
            qid = q.get("question_id")
            all_qids.append(qid)
            if q.get("provenance") != PROVENANCE_LABEL:
                problems.append(f"{qid}: question provenance must be GENERATED")
            if not str(qid).startswith(str(q.get("scene_id")) + ":"):
                problems.append(f"{qid}: question id must start with scene id")
            if not q.get("text") or q.get("answer") not in (0, 1):
                problems.append(f"{qid}: malformed question record")
            if q.get("scene_id") in reserved_ids:
                problems.append(f"{qid}: reserved scene content must not appear")
    if len(all_qids) != len(set(all_qids)):
        problems.append("question ids must be unique")
    for part in dev.get("splits", {}).values():
        if part.get("n_scenes") != len(part.get("scene_ids", [])):
            problems.append(f"{part.get('split')}: n_scenes mismatch")
        if part.get("n_questions") != len(part.get("question_ids", [])):
            problems.append(f"{part.get('split')}: n_questions mismatch")
    return problems
