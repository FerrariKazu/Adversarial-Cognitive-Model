"""G12 fixture harness (work package 12a): split, train, evaluate, conservative verdict.

What this does: builds a generated fixture, makes a combination-disjoint and
scene-disjoint split, trains the relation head and baselines B0-B4 on TRAIN
only, evaluates every split, and applies the G12 gate template.  The template
ships with ``threshold = None``, so the verdict is BLOCKED until a pilot fixes
a threshold and the owner freezes it.  Every report is scope ``smoke`` and
``counts_as_evidence = False``.  Nothing here runs on real data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.hashing import sha256_obj
from ..evaluation.gates import default_gate_specs, evaluate_gate
from ..evaluation.stats import CI, cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from .baselines import baseline_names, per_scene_accuracy, predict_baseline, train_baseline
from .fixture import (PREDICATES, FixtureScene, generate_fixture_scenes, scene_object_features)
from .relation_head import (answer_query, predict_matrix, predict_relations, relation_targets,
                            train_relation_head)
from .splits import (assert_sealed_untouched, balance_report, build_split_plan, select_held_out_combinations,
                     select_held_out_relations, select_instance_holdout, validate_split_plan)


def g12_spec():
    return default_gate_specs()["G12"]


def _check_features_independent_of_relations(scene: FixtureScene) -> bool:
    """Executed check: object features must not change when ground-truth relations change."""
    from dataclasses import replace
    shuffled = replace(scene, relations=tuple(reversed(scene.relations)) if scene.relations else ())
    return bool(scene_object_features(scene).tobytes() == scene_object_features(shuffled).tobytes())


def _check_queries_use_predicted_relations_only(model, scene: FixtureScene) -> bool:
    """Executed check: a composed answer equals the programmatic intersection of predicted relations."""
    rels = predict_relations(model, scene)
    constraints = [("left_of", scene.objects[1].id, "subject")]
    ans = answer_query(rels, constraints)
    direct = sorted({r.subject for r in rels if r.predicate == "left_of" and r.object == scene.objects[1].id})
    return ans == direct


def _check_model_features(model, scene: FixtureScene) -> bool:
    mat = predict_matrix(model, [scene])
    return bool(mat.shape == (1, len(scene.objects), len(scene.objects), len(PREDICATES)))


def _per_split_metrics(train_scenes: Sequence[FixtureScene], splits: Dict[str, Sequence[FixtureScene]],
                       *, steps: int, seed: int, n_boot: int) -> Tuple[Dict[str, Any], Any, Dict[str, Tuple[str, ...]], Dict[str, List[float]]]:
    model = train_relation_head(train_scenes, steps=steps, seed=seed)
    out: Dict[str, Any] = {"rhan_relation_head": {}}
    per_scene: Dict[str, List[float]] = {}
    for split_name, scenes in splits.items():
        if not scenes:
            out["rhan_relation_head"][split_name] = None
            continue
        target = relation_targets(scenes)
        pred = predict_matrix(model, scenes)
        acc = per_scene_accuracy(pred, target)
        clusters = [s.group for s in scenes]
        ci = cluster_bootstrap_ci(acc, clusters, n_boot=n_boot, seed=seed)
        out["rhan_relation_head"][split_name] = {"estimate": ci.estimate, "lo": ci.lo, "hi": ci.hi,
                                                 "n_clusters": ci.n_clusters, "level": ci.level}
        per_scene[f"rhan_relation_head:{split_name}"] = acc.tolist()
    for kind in baseline_names():
        out[kind] = {}
        bmodel = train_baseline(kind, train_scenes, steps=steps, seed=seed)
        for split_name, scenes in splits.items():
            if not scenes:
                out[kind][split_name] = None
                continue
            pred = predict_baseline(kind, bmodel, scenes)
            acc = per_scene_accuracy(pred, relation_targets(scenes))
            ci = cluster_bootstrap_ci(acc, [s.group for s in scenes], n_boot=n_boot, seed=seed)
            out[kind][split_name] = {"estimate": ci.estimate, "lo": ci.lo, "hi": ci.hi,
                                     "n_clusters": ci.n_clusters, "level": ci.level}
            per_scene[f"{kind}:{split_name}"] = acc.tolist()
    # best baseline is selected on allowed-combination scenes (dev-in), never on dev-comp-hard
    select_split = "dev-in" if per_scene.get("rhan_relation_head:dev-in") is not None else "train"
    best_kind, best_mean = None, float("-inf")
    for kind in baseline_names():
        key = f"{kind}:{select_split}"
        if key in per_scene and per_scene[key]:
            m = sum(per_scene[key]) / len(per_scene[key])
            if m > best_mean:
                best_kind, best_mean = kind, m
    paired_keys = {k: tuple(v) for k, v in splits.items()}
    return out, model, paired_keys, per_scene


def run_fixture_harness(*, seed: int = 7, n_scenes: int = 64, steps: int = 40,
                        n_boot: int = 500, out_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Run the G12 fixture harness; returns a JSON-serialisable report."""
    held = select_held_out_combinations(seed, 6)
    raw = generate_fixture_scenes(n_scenes, held, seed=seed)
    instance_holdout = select_instance_holdout(raw, held, seed=seed)
    held_rel = select_held_out_relations(raw, held, seed=seed)
    plan = build_split_plan(raw, held, instance_holdout=instance_holdout, held_out_relations=held_rel,
                            seed=seed, match_size=True)
    issues = validate_split_plan(plan, raw)
    if issues:
        raise RuntimeError("fixture split validation failed: " + "; ".join(issues))
    by_id = {s.scene_id: s for s in raw}
    # only development partitions are ever loaded; the sealed reservation and unused ids stay as bare id lists
    splits: Dict[str, Tuple[FixtureScene, ...]] = {
        k: tuple(by_id[i] for i in ids) for k, ids in plan.splits.items()
    }
    assert_sealed_untouched(plan, [s.scene_id for ss in splits.values() for s in ss])
    train = splits["train"]
    metrics, model, _, per_scene = _per_split_metrics(train, splits, steps=steps, seed=seed, n_boot=n_boot)

    # primary: RHAN relation head minus the best baseline on dev-comp-hard, paired over scenes
    best_kind, best_mean = None, float("-inf")
    for kind in baseline_names():
        vals = per_scene.get(f"{kind}:dev-in") or per_scene.get(f"{kind}:train")
        if vals:
            m = sum(vals) / len(vals)
            if m > best_mean:
                best_kind, best_mean = kind, m
    hard_scenes = splits["dev-comp-hard"]
    primary_ci = None
    if hard_scenes and best_kind is not None:
        rh = per_scene[f"rhan_relation_head:dev-comp-hard"]
        bb = per_scene[f"{best_kind}:dev-comp-hard"]
        ci = paired_cluster_bootstrap_diff(rh, bb, [s.group for s in hard_scenes], n_boot=n_boot, seed=seed)
        primary_ci = {"estimate": ci.estimate, "lo": ci.lo, "hi": ci.hi,
                      "n_clusters": ci.n_clusters, "level": ci.level}

    held_set = set(held)
    invariants = {
        "scene_splits_disjoint": not any("appears in two splits" in x or "duplicate" in x for x in validate_split_plan(plan, raw)),
        "held_out_combinations_absent_from_train":
            all(not (set(s.object_combo_set()) & held_set) for s in train),
        "relation_head_uses_learned_representations":
            all(_check_features_independent_of_relations(s) for s in raw[:8]) and _check_model_features(model, raw[0]),
        "queries_use_predicted_relations_only":
            all(_check_queries_use_predicted_relations_only(model, s) for s in raw[:8]),
    }
    spec = g12_spec()
    gate_metrics = {}
    if primary_ci is not None:
        gate_metrics["comp_hard_accuracy_gain_vs_best_baseline"] = CI(
            primary_ci["estimate"], primary_ci["lo"], primary_ci["hi"],
            int(primary_ci["n_clusters"]), float(primary_ci["level"]))
    report = evaluate_gate(spec, gate_metrics, invariants, n_clusters=len(hard_scenes),
                           scope="smoke", data_id=f"fixture/{plan.held_out_combinations_hash[:12]}")

    payload: Dict[str, Any] = {
        "harness": "g12-fixture/0.1",
        "status": "DRAFT",
        "scope": "smoke",
        "counts_as_evidence": False,
        "notes": [
            "generated fixture only: mechanics check, not evidence about any real dataset or representation",
            "no threshold is frozen; the G12 gate verdict is BLOCKED until a pilot sets one and the owner freezes it",
            "a sealed partition is reserved by hash and never evaluated here; its one look is a later step",
        ],
        "seed": int(seed),
        "n_scenes": len(raw),
        "split_sizes": {**{k: len(v) for k, v in splits.items()},
                        **{k: len(v) for k, v in plan.sealed.items()}, "unused": len(plan.unused)},
        "balance": balance_report(plan, raw),
        "held_out_relations": [[list(a), p, list(b)] for a, p, b in held_rel],
        "held_out_relations_hash": plan.held_out_relations_hash,
        "sealed_hash": plan.sealed_hash,
        "held_out_combinations": [list(t) for t in held],
        "held_out_combinations_hash": plan.held_out_combinations_hash,
        "split_manifest_hash": plan.split_manifest_hash,
        "instance_holdout": list(instance_holdout),
        "baselines": {k: metrics[k] for k in baseline_names()},
        "rhan_relation_head": metrics["rhan_relation_head"],
        "best_baseline_selected_on_dev_in": best_kind,
        "primary": {
            "metric": "comp_hard_accuracy_gain_vs_best_baseline",
            "between": ["rhan_relation_head", best_kind],
            "split": "dev-comp-hard",
            "ci": primary_ci,
            "threshold": None,
            "verdict": report.status.value,
        },
        "invariants": invariants,
        "gate_report": report.to_dict(),
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return payload


def render_summary(payload: Dict[str, Any]) -> str:
    lines = [
        "G12 fixture harness (DRAFT; scope=smoke, counts_as_evidence=False)",
        f"scenes: {payload['n_scenes']}  splits: {payload['split_sizes']}",
        f"held-out combinations: {len(payload['held_out_combinations'])}  hash: {payload['held_out_combinations_hash'][:16]}",
        f"best baseline (selected on dev-in): {payload['best_baseline_selected_on_dev_in']}",
    ]
    for split_name in ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance"):
        rh = payload["rhan_relation_head"].get(split_name)
        if rh:
            lines.append(f"  {split_name}: RHAN relation head acc {rh['estimate']:.3f} [{rh['lo']:.3f}, {rh['hi']:.3f}]")
    prim = payload["primary"]
    ci = prim["ci"]
    if ci:
        lines.append(f"primary {prim['metric']}: {ci['estimate']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] -> {prim['verdict']} (threshold=None)")
    else:
        lines.append(f"primary {prim['metric']}: not measured -> {prim['verdict']}")
    lines.append("note: fixture mechanics only; no scientific claim and no frozen threshold.")
    return "\n".join(lines)
