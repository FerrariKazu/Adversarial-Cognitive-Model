"""Deterministic toy corpus builder for the WP12b combination-fraction ladder.

All content here is GENERATED toy data and is never evidence about a real image.
The builder generates enough scenes so that every combination-fraction rung can
train on an equal number of scene groups/questions and every development split
has at least the configured number of scene groups.  Failures raise instead of
silently shrinking a split.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .generator import (TOY_COLORS, TOY_MATERIALS, TOY_SHAPES, CombinationLadder,
                        combination_ladder, generate_toy_scenes)
from .splits import (SplitPlan, build_split_plan, select_held_out_relations,
                     select_instance_holdout, validate_split_plan)

Combo = Tuple[str, str, str]
RelCombo = Tuple[Combo, str, Combo]

ALL_COMBOS: Tuple[Combo, ...] = tuple(
    (c, s, m) for c in TOY_COLORS for s in TOY_SHAPES for m in TOY_MATERIALS)
PREDICATES = ("left_of", "right_of", "above", "below")


@dataclass(frozen=True)
class ToyCorpus:
    scenes: List[Any]
    plan: SplitPlan
    ladder: CombinationLadder
    held_relations: Tuple[RelCombo, ...]
    instance_holdout: Tuple[str, ...]
    generation: Dict[str, Any]


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{value}".encode("utf-8")).hexdigest()


def choose_held_relations(ladder: CombinationLadder, seed: int = 7, n: int = 4) -> Tuple[RelCombo, ...]:
    """Deterministically choose held-out relational compositions.

    Each chosen relation has two distinct (color, shape) descriptors and at
    least one combination outside the smallest rung's allowed set, so the
    smallest rung's training scenes cannot accidentally contain it.
    """
    held = set(ladder.held_out)
    allowed = [t for t in ALL_COMBOS if t not in held]
    smallest = set(ladder[-1]["train_allowed"])
    candidates: List[RelCombo] = []
    for a in allowed:
        for b in allowed:
            if a == b or (a[0], a[1]) == (b[0], b[1]):
                continue
            if not ((a not in smallest) or (b not in smallest)):
                continue
            for pred in PREDICATES:
                candidates.append((a, pred, b))
    if not candidates:
        raise ValueError("no held-out relation candidate avoids the smallest rung")
    ranked = sorted(candidates, key=lambda rc: _rank(seed, "rel:" + repr(rc)))
    picked: List[RelCombo] = []
    # Prefer varied predicates/combos deterministically without tuning on results.
    for rc in ranked:
        if rc in picked:
            continue
        picked.append(rc)
        if len(picked) >= max(0, int(n)):
            break
    if len(picked) < max(0, int(n)):
        raise ValueError("not enough held-out relation candidates")
    return tuple(sorted(picked))


def _front_pool(allowed: Sequence[Combo], exclude: set, limit: int) -> List[Combo]:
    pool = sorted(set(allowed) - set(exclude))
    if not pool:
        raise ValueError("empty combination pool for a rung tier")
    if len(pool) > int(limit):
        pool = sorted(pool, key=lambda t: _rank(0, repr(t)))[:int(limit)]
    return pool


def build_pilot_corpus(seed: int = 7,
                       train_fractions: Sequence[float] = (0.8, 0.4, 0.2),
                       holdout_fraction: float = 0.2,
                       n_train_groups_per_rung: int = 500,
                       n_eval_groups_per_split: int = 200,
                       image_size: int = 224,
                       views_per_scene: int = 2,
                       n_objects: int = 4,
                       n_held_relations: int = 4,
                       sealed_fraction: float = 0.3,
                       max_attempts: int = 6,
                       pair_materials: bool = False) -> ToyCorpus:
    """Build one complete generated corpus and split plan that meets the targets."""
    K = int(n_train_groups_per_rung)
    M = int(n_eval_groups_per_split)
    if K < 1 or M < 1:
        raise ValueError("n_train_groups_per_rung and n_eval_groups_per_split must be >= 1")
    if int(n_objects) < 2:
        raise ValueError("n_objects must be at least 2 for relation questions")

    ladder = combination_ladder(seed=int(seed), train_fractions=tuple(train_fractions),
                                holdout_fraction=float(holdout_fraction),
                                pair_materials=bool(pair_materials))
    held = list(ladder.held_out)
    held_set = set(held)
    held_rel = choose_held_relations(ladder, seed=int(seed), n=int(n_held_relations))
    allowed_all = [t for t in ALL_COMBOS if t not in held_set]
    r80 = set(ladder[0]["train_allowed"])
    r40 = set(ladder[1]["train_allowed"])
    r20 = set(ladder[2]["train_allowed"])
    mid_pool = sorted(r40 - r20)
    high_pool = sorted(r80 - r40)
    if pair_materials:
        # A tier difference can hold too few colour-shape pairs for one scene; use the whole rung.
        mid_pool, high_pool = sorted(r40), sorted(r80)
    if not mid_pool or not high_pool:
        raise ValueError("combination ladder has no mid/high combination tier")

    dev_names = ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance")
    multiplier = 1.0
    last_report: Dict[str, Any] = {}
    for attempt in range(int(max_attempts)):
        core_n = int(math.ceil(3.30 * K * multiplier))
        mid_n = int(math.ceil(1.00 * K * multiplier))
        high_n = int(math.ceil(1.00 * K * multiplier))
        mix_n = int(math.ceil(8.00 * M * multiplier))
        rel_n = int(math.ceil(1.80 * M * multiplier))

        scenes: List[Any] = []
        scenes.extend(generate_toy_scenes(core_n, allowed_combinations=sorted(r20), seed=int(seed) * 100 + 1,
                                          image_size=int(image_size), views_per_scene=int(views_per_scene),
                                          n_objects_range=(int(n_objects), int(n_objects)),
                                          instance_prefix="core"))
        scenes.extend(generate_toy_scenes(mid_n, allowed_combinations=mid_pool, seed=int(seed) * 100 + 2,
                                          image_size=int(image_size), views_per_scene=int(views_per_scene),
                                          n_objects_range=(int(n_objects), int(n_objects)),
                                          instance_prefix="mid"))
        scenes.extend(generate_toy_scenes(high_n, allowed_combinations=high_pool, seed=int(seed) * 100 + 3,
                                          image_size=int(image_size), views_per_scene=int(views_per_scene),
                                          n_objects_range=(int(n_objects), int(n_objects)),
                                          instance_prefix="high"))
        scenes.extend(generate_toy_scenes(mix_n, allowed_combinations=None, seed=int(seed) * 100 + 4,
                                          image_size=int(image_size), views_per_scene=int(views_per_scene),
                                          n_objects_range=(int(n_objects), int(n_objects)),
                                          held_out_combinations=tuple(held), instance_prefix="mix"))
        n_rel = max(1, len(held_rel))
        for j, rel in enumerate(held_rel):
            n_j = int(rel_n // n_rel) + (1 if j < (rel_n % n_rel) else 0)
            if n_j < 1:
                raise ValueError("not enough target relation scenes planned")
            scenes.extend(generate_toy_scenes(n_j, allowed_combinations=allowed_all,
                                              seed=int(seed) * 100 + 5 + j,
                                              image_size=int(image_size), views_per_scene=int(views_per_scene),
                                              n_objects_range=(int(n_objects), int(n_objects)),
                                              target_relation=rel, instance_prefix=f"rel{j}"))

        fixtures = [s.to_fixture_scene() for s in scenes]
        inst = select_instance_holdout(fixtures, held, seed=int(seed))
        plan = build_split_plan(fixtures, held, instance_holdout=inst, held_out_relations=held_rel,
                                seed=int(seed), sealed_fraction=float(sealed_fraction), match_size=True)
        issues = validate_split_plan(plan, fixtures)

        by_id = {s.scene_id: s for s in scenes}
        train_scenes = [by_id[sid] for sid in sorted(plan.splits.get("train", ()))]
        eligible_counts = {}
        for rung in ladder:
            allowed = set(rung["train_allowed"])
            eligible_counts[rung["name"] if "name" in rung else f"rung-{int(round(rung['train_fraction']*100))}"] = sum(
                1 for sc in train_scenes if all(o.attribute_triple() in allowed for o in sc.objects))
        split_groups = {}
        for name in dev_names:
            split_groups[name] = len({by_id[sid].group_id for sid in plan.splits.get(name, ())})
        split_groups["train"] = len({sc.group_id for sc in train_scenes})
        ok = (not issues
              and all(v >= K for v in eligible_counts.values())
              and all(split_groups[name] >= M for name in dev_names))
        last_report = {"attempt": attempt, "issues": issues, "train_eligible": eligible_counts,
                       "dev_groups": split_groups, "n_scenes": len(scenes)}
        if ok:
            generation = {
                "attempts": attempt + 1,
                "core_groups": core_n,
                "mid_groups": mid_n,
                "high_groups": high_n,
                "held_mix_groups": mix_n,
                "held_relation_groups": rel_n,
                "tier_pools": {"mid": [list(t) for t in mid_pool], "high": [list(t) for t in high_pool]},
                "split_group_counts": split_groups,
                "train_eligible_per_rung": eligible_counts,
                "sealed_fraction": float(sealed_fraction),
            }
            return ToyCorpus(scenes=scenes, plan=plan, ladder=ladder, held_relations=held_rel,
                             instance_holdout=tuple(inst), generation=generation)
        multiplier *= 1.5
    raise RuntimeError(f"could not build a corpus meeting the size targets after {max_attempts} attempts: {last_report}")
