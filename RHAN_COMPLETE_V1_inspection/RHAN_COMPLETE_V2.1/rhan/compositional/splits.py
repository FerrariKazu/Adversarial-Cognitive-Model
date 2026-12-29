"""G12 split builder: combination-, relation- and group-disjoint, with a sealed reservation.

Rules enforced here (see ``docs/G12_SPEC.md`` section 3):

* every GROUP of scenes (a whole real-world sequence, or the scene id when no group is given) belongs to exactly one
  partition, so near-duplicate views of one capture can never straddle a split;
* a held-out object-attribute combination may not appear in ANY scene of train, dev-in, dev-instance, sealed-in or
  sealed-instance, including as a background object;
* a held-out RELATIONAL composition (combination, predicate, combination) may not appear in those partitions either;
  ``dev-comp-rel`` holds scenes whose objects are all familiar but whose relational composition is new;
* ``dev-comp-easy`` has exactly one held-out object combination, ``dev-comp-hard`` two or more; with ``match_size=True``
  surplus easy scenes are dropped (recorded in ``unused``) so that difficulty is not confounded with object count;
* a sealed partition is RESERVED up front by hashing: its ids are fixed and hashed here, the development harness never
  loads them, and they are opened once after the freeze.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.hashing import sha256_obj
from .fixture import PREDICATES, FixtureScene, all_attribute_triples

Combo = Tuple[str, str, str]
RelCombo = Tuple[Combo, str, Combo]

SPLIT_NAMES = ("train", "dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance")
SEALED_NAMES = ("sealed-in", "sealed-comp-easy", "sealed-comp-hard", "sealed-comp-rel", "sealed-instance")
_KIND_PRIORITY = ("comp-hard", "comp-easy", "comp-rel", "instance", "in")      # highest priority first
_KIND_TO_DEV = {"comp-hard": "dev-comp-hard", "comp-easy": "dev-comp-easy", "comp-rel": "dev-comp-rel", "instance": "dev-instance"}
_KIND_TO_SEALED = {"comp-hard": "sealed-comp-hard", "comp-easy": "sealed-comp-easy", "comp-rel": "sealed-comp-rel",
                   "instance": "sealed-instance", "in": "sealed-in"}


def _rel_list(rels: Iterable[RelCombo]) -> List[list]:
    return [[list(a), p, list(b)] for a, p, b in rels]


@dataclass(frozen=True)
class SplitPlan:
    splits: Dict[str, Tuple[str, ...]]
    held_out_combinations: Tuple[Combo, ...]
    held_out_combinations_hash: str
    split_manifest_hash: str
    notes: Tuple[str, ...] = ()
    held_out_relations: Tuple[RelCombo, ...] = ()
    held_out_relations_hash: str = ""
    sealed: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    sealed_hash: str = ""
    unused: Tuple[str, ...] = ()
    instance_holdout: Tuple[str, ...] = ()

    @property
    def toy_reserved_holdout(self) -> Dict[str, Tuple[str, ...]]:
        """Reporting alias for the synthetic reserved partition (keeps sealed internals compatible)."""
        return self.sealed

    @property
    def toy_reserved_holdout_hash(self) -> str:
        return self.sealed_hash

    def to_dict(self) -> Dict[str, object]:
        return {
            "splits": {k: list(v) for k, v in self.splits.items()},
            "held_out_combinations": [list(t) for t in self.held_out_combinations],
            "held_out_combinations_hash": self.held_out_combinations_hash,
            "held_out_relations": _rel_list(self.held_out_relations),
            "held_out_relations_hash": self.held_out_relations_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "sealed": {k: list(v) for k, v in self.sealed.items()},
            "sealed_hash": self.sealed_hash,
            "unused": list(self.unused),
            "instance_holdout": list(self.instance_holdout),
            "notes": list(self.notes),
        }


def sealed_ids(plan: SplitPlan) -> frozenset:
    return frozenset(i for ids in plan.sealed.values() for i in ids)


def assert_sealed_untouched(plan: SplitPlan, used_scene_ids: Iterable[str]) -> None:
    """Raise if any scene id that was trained on or evaluated belongs to the sealed reservation."""
    hit = sealed_ids(plan) & set(used_scene_ids)
    if hit:
        raise RuntimeError(f"toy_reserved_holdout scene ids were used before the freeze: {sorted(hit)[:5]}")


def toy_reserved_ids(plan: SplitPlan) -> frozenset:
    return sealed_ids(plan)


def assert_toy_reserved_holdout_untouched(plan: SplitPlan, used_scene_ids: Iterable[str]) -> None:
    """Reporting alias for the preserved toy_reserved_holdout isolation check."""
    assert_sealed_untouched(plan, used_scene_ids)


def _rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{value}".encode("utf-8")).hexdigest()


def scene_relation_combos(scene: FixtureScene) -> Tuple[RelCombo, ...]:
    """The set of (subject combination, predicate, object combination) compositions present in a scene."""
    combo = {o.id: o.attribute_triple() for o in scene.objects}
    return tuple(sorted({(combo[r.subject], r.predicate, combo[r.object])
                         for r in scene.relations if r.subject in combo and r.object in combo}))


def select_held_out_combinations(seed: int = 7, n: int = 6, *,
                                 triples: Optional[Iterable[Combo]] = None) -> List[Combo]:
    """Deterministically choose object-attribute combinations to hold out."""
    pool = [tuple(t) for t in (triples if triples is not None else all_attribute_triples())]
    pool = sorted(set(pool))
    if not pool:
        raise ValueError("no attribute combinations to hold out")
    k = max(1, min(int(n), len(pool) - 1))
    return sorted(pool, key=lambda t: _rank(seed, "/".join(t)))[:k]


def select_held_out_relations(scenes: Sequence[FixtureScene], held_out_combinations: Iterable[Combo],
                              seed: int = 7, n: int = 4, *, min_support: int = 2,
                              max_support_fraction: float = 0.08) -> List[RelCombo]:
    """Choose relational compositions to hold out among scenes whose object combinations are all allowed.

    A composition must occur in at least ``min_support`` groups (so the held-out split is not empty) and in at most
    ``max(min_support, max_support_fraction * groups)`` groups (so training is not depleted).  When nothing qualifies,
    support 1 is accepted; when still nothing, the list is empty and the caller records that no relation was held out.
    """
    held = {tuple(t) for t in held_out_combinations}
    eligible = [s for s in scenes if not (set(s.object_combo_set()) & held)]
    if not eligible:
        return []
    support: Dict[RelCombo, set] = {}
    for s in eligible:
        for rc in scene_relation_combos(s):
            support.setdefault(rc, set()).add(s.group)
    n_groups = len({s.group for s in eligible})
    cap = max(int(min_support), int(math.ceil(float(max_support_fraction) * n_groups)))
    cand: List[RelCombo] = []
    for floor in (int(min_support), 1):
        cand = [rc for rc, g in support.items() if floor <= len(g) <= cap]
        if cand:
            break
    if not cand:
        return []
    return sorted(sorted(cand, key=lambda rc: _rank(seed, repr(rc)))[:max(0, int(n))])


def select_instance_holdout(scenes: Sequence[FixtureScene], held_out_combinations: Sequence[Combo],
                            seed: int = 7, fraction: float = 0.25) -> Tuple[str, ...]:
    """Choose object-instance ids for ``dev-instance`` from scenes with allowed combinations."""
    held = {tuple(t) for t in held_out_combinations}
    ids = sorted({iid for s in scenes if not (set(s.object_combo_set()) & held) for iid in s.instance_ids})
    if not ids:
        return ()
    k = max(1, int(round(len(ids) * float(fraction))))
    return tuple(sorted(ids, key=lambda x: _rank(seed, x))[:k])


def _group_combos(members: Sequence[FixtureScene]) -> set:
    return {c for s in members for c in s.object_combo_set()}


def _group_relcombos(members: Sequence[FixtureScene]) -> set:
    return {c for s in members for c in scene_relation_combos(s)}


def _kind(members: Sequence[FixtureScene], held: set, held_rel: set, inst_hold: set) -> str:
    """Category of a whole group, from the UNION of what its scenes contain (a lone scene is its own group)."""
    n_hit = len(_group_combos(members) & held)
    if n_hit >= 2:
        return "comp-hard"
    if n_hit == 1:
        return "comp-easy"
    if held_rel and (_group_relcombos(members) & held_rel):
        return "comp-rel"
    if inst_hold & {i for s in members for i in s.instance_ids}:
        return "instance"
    return "in"


def build_split_plan(scenes: Sequence[FixtureScene],
                     held_out_combinations: Iterable[Combo],
                     *, instance_holdout: Sequence[str] = (),
                     held_out_relations: Iterable[RelCombo] = (),
                     seed: int = 7, sealed_fraction: float = 0.3, min_dev_per_kind: int = 2,
                     match_size: bool = False) -> SplitPlan:
    held = tuple(sorted({tuple(t) for t in held_out_combinations}))
    if not held:
        raise ValueError("held_out_combinations must not be empty")
    if not 0.0 <= float(sealed_fraction) < 1.0:
        raise ValueError("sealed_fraction must be in [0, 1)")
    held_rel = tuple(sorted({(tuple(a), str(p), tuple(b)) for a, p, b in held_out_relations}))
    held_set, rel_set, inst_hold = set(held), set(held_rel), set(instance_holdout)

    groups: Dict[str, List[FixtureScene]] = {}
    seen: set = set()
    for scene in sorted(scenes, key=lambda s: s.scene_id):
        if scene.scene_id in seen:
            raise ValueError(f"duplicate scene id: {scene.scene_id}")
        seen.add(scene.scene_id)
        groups.setdefault(scene.group, []).append(scene)

    by_kind: Dict[str, List[str]] = {k: [] for k in _KIND_PRIORITY}
    size_of: Dict[str, int] = {}
    for gid, members in groups.items():
        by_kind[_kind(members, held_set, rel_set, inst_hold)].append(gid)
        size_of[gid] = int(round(sum(len(s.objects) for s in members) / len(members)))

    unused_groups: List[str] = []
    if match_size:
        easy, hard = by_kind["comp-easy"], by_kind["comp-hard"]
        kept: List[str] = []
        for size in sorted({size_of[g] for g in easy}):
            e = sorted((g for g in easy if size_of[g] == size), key=lambda g: _rank(seed, "match:" + g))
            h = [g for g in hard if size_of[g] == size]
            kept.extend(e[:len(h)])
            unused_groups.extend(e[len(h):])
        by_kind["comp-easy"] = kept

    splits: Dict[str, List[str]] = {k: [] for k in SPLIT_NAMES}
    sealed: Dict[str, List[str]] = {k: [] for k in SEALED_NAMES}
    members_of = lambda gid: [s.scene_id for s in groups[gid]]
    for kind, gids in by_kind.items():
        ordered = sorted(gids, key=lambda g: _rank(seed, "sealed:" + g))
        n_sealed = min(int(math.floor(float(sealed_fraction) * len(ordered))), max(0, len(ordered) - int(min_dev_per_kind)))
        for g in ordered[:n_sealed]:
            sealed[_KIND_TO_SEALED[kind]].extend(members_of(g))
        for g in ordered[n_sealed:]:
            if kind == "in":
                target = "train" if int(_rank(seed, g)[:8], 16) % 100 < 75 else "dev-in"
            else:
                target = _KIND_TO_DEV[kind]
            splits[target].extend(members_of(g))
    unused = tuple(sorted(i for g in unused_groups for i in members_of(g)))

    tuple_splits = {k: tuple(sorted(v)) for k, v in splits.items()}
    tuple_sealed = {k: tuple(sorted(v)) for k, v in sealed.items()}
    notes = (
        "sealed partition is RESERVED here by hashing: ids are fixed and hashed now, the development harness never loads them, "
        "and they are opened once after the freeze",
    )
    if unused:
        notes += (f"match_size dropped {len(unused)} surplus easy scene(s); they are listed in 'unused', never silently removed",)
    if not held_rel:
        notes += ("no relational composition was held out; dev-comp-rel is empty",)
    return SplitPlan(
        splits=tuple_splits, held_out_combinations=held,
        held_out_combinations_hash=sha256_obj([list(t) for t in held])[:32],
        split_manifest_hash=sha256_obj({k: list(v) for k, v in tuple_splits.items()})[:32],
        notes=notes, held_out_relations=held_rel, held_out_relations_hash=sha256_obj(_rel_list(held_rel))[:32],
        sealed=tuple_sealed, sealed_hash=sha256_obj({k: list(v) for k, v in tuple_sealed.items()})[:32],
        unused=unused, instance_holdout=tuple(sorted(inst_hold)))


def balance_report(plan: SplitPlan, scenes: Sequence[FixtureScene]) -> Dict[str, Dict[str, float]]:
    """Per partition: number of scenes, mean objects per scene and the fraction of objects in a held-out combination."""
    by_id = {s.scene_id: s for s in scenes}
    held = set(plan.held_out_combinations)
    out: Dict[str, Dict[str, float]] = {}
    for name, ids in [*plan.splits.items(), *plan.sealed.items()]:
        ss = [by_id[i] for i in ids if i in by_id]
        n_obj = sum(len(s.objects) for s in ss)
        n_held = sum(1 for s in ss for o in s.objects if o.attribute_triple() in held)
        out[name] = {"n_scenes": float(len(ss)), "mean_objects": (n_obj / len(ss)) if ss else 0.0,
                     "held_out_object_fraction": (n_held / n_obj) if n_obj else 0.0}
    return out


def validate_split_plan(plan: SplitPlan, scenes: Sequence[FixtureScene], *, max_size_gap: float = 0.5) -> List[str]:
    """Return a list of problems (empty means valid).  Executes real checks, never assumes."""
    by_id: Dict[str, FixtureScene] = {}
    problems: List[str] = []
    for s in scenes:
        if s.scene_id in by_id:
            problems.append(f"duplicate scene id: {s.scene_id}")
        by_id[s.scene_id] = s
        ids = set(s.object_ids)
        if len(ids) != len(s.objects):
            problems.append(f"{s.scene_id}: duplicate object id")
        for r in s.relations:
            if r.subject not in ids or r.object not in ids:
                problems.append(f"{s.scene_id}: relation references a missing object: {r}")
            if r.predicate not in PREDICATES:
                problems.append(f"{s.scene_id}: unknown predicate {r.predicate!r}")

    assigned: Dict[str, str] = {}
    named = ([(n, plan.splits.get(n, ())) for n in SPLIT_NAMES] + [(n, plan.sealed.get(n, ())) for n in SEALED_NAMES]
             + [("unused", plan.unused)])
    for name, ids in named:
        for sid in ids:
            if sid in assigned:
                problems.append(f"scene {sid} appears in two splits: {assigned[sid]} and {name}")
            assigned[sid] = name
            if sid not in by_id:
                problems.append(f"{name}: unknown scene id {sid}")
    for sid in by_id:
        if sid not in assigned:
            problems.append(f"scene {sid} is not assigned to any split")
    if set(plan.splits) != set(SPLIT_NAMES):
        problems.append(f"unexpected split names: {sorted(set(plan.splits) ^ set(SPLIT_NAMES))}")
    if plan.sealed and set(plan.sealed) != set(SEALED_NAMES):
        problems.append(f"unexpected sealed names: {sorted(set(plan.sealed) ^ set(SEALED_NAMES))}")

    by_group: Dict[str, set] = {}
    for sid, s in by_id.items():
        by_group.setdefault(s.group, set()).add(assigned.get(sid))
    for g, parts in by_group.items():
        if len(parts) > 1:
            problems.append(f"group {g!r} is spread over several partitions: {sorted(map(str, parts))}")

    held, held_rel, inst = set(plan.held_out_combinations), set(plan.held_out_relations), set(plan.instance_holdout)
    familiar = ("train", "dev-in", "dev-instance", "sealed-in", "sealed-instance")
    in_plan = lambda name: plan.splits.get(name, ()) if name in SPLIT_NAMES else plan.sealed.get(name, ())
    for name in familiar:
        for sid in in_plan(name):
            s = by_id.get(sid)
            if s is None:
                continue
            leak = set(s.object_combo_set()) & held
            if leak:
                problems.append(f"{name} scene {sid} contains held-out combination(s): {sorted(leak)}")
            rleak = set(scene_relation_combos(s)) & held_rel
            if rleak:
                problems.append(f"{name} scene {sid} contains held-out relation composition(s): {sorted(map(repr, rleak))}")
    for name in ("train", "dev-in", "sealed-in"):
        for sid in in_plan(name):
            s = by_id.get(sid)
            if s is not None and inst & set(s.instance_ids):
                problems.append(f"{name} scene {sid} contains a held-out instance")
    group_members: Dict[str, List[FixtureScene]] = {}
    for sc in by_id.values():
        group_members.setdefault(sc.group, []).append(sc)

    def _groups_in(name: str) -> List[str]:
        return sorted({by_id[i].group for i in in_plan(name) if i in by_id})

    for kind in ("comp-easy", "comp-hard"):
        for name in (_KIND_TO_DEV[kind], _KIND_TO_SEALED[kind]):
            for g in _groups_in(name):
                n_hit = len(_group_combos(group_members[g]) & held)
                if kind == "comp-easy" and n_hit != 1:
                    problems.append(f"{name} group {g!r} has {n_hit} held-out combinations, expected 1")
                if kind == "comp-hard" and n_hit < 2:
                    problems.append(f"{name} group {g!r} has {n_hit} held-out combinations, expected >=2")
    for name in ("dev-comp-rel", "sealed-comp-rel"):
        for g in _groups_in(name):
            mem = group_members[g]
            if _group_combos(mem) & held:
                problems.append(f"{name} group {g!r} has a held-out object combination; it must be object-familiar")
            if not (_group_relcombos(mem) & held_rel):
                problems.append(f"{name} group {g!r} has no held-out relation composition")
    if not plan.splits.get("train"):
        problems.append("train split is empty")

    sizes: Dict[str, List[int]] = {"comp-easy": [], "comp-hard": []}
    for kind in sizes:
        for name in (_KIND_TO_DEV[kind], _KIND_TO_SEALED[kind]):
            sizes[kind].extend(len(by_id[i].objects) for i in in_plan(name) if i in by_id)
    if sizes["comp-easy"] and sizes["comp-hard"]:
        gap = abs(sum(sizes["comp-hard"]) / len(sizes["comp-hard"]) - sum(sizes["comp-easy"]) / len(sizes["comp-easy"]))
        if gap > float(max_size_gap):
            problems.append(f"difficulty is confounded with scene size: mean objects differ by {gap:.2f} between "
                            f"comp-easy and comp-hard (limit {max_size_gap}); rebuild with match_size=True")

    if plan.held_out_combinations_hash != sha256_obj([list(t) for t in plan.held_out_combinations])[:32]:
        problems.append("held-out combination hash does not match the list")
    if plan.held_out_relations_hash != sha256_obj(_rel_list(plan.held_out_relations))[:32]:
        problems.append("held-out relation hash does not match the list")
    if plan.sealed_hash != sha256_obj({k: list(v) for k, v in plan.sealed.items()})[:32]:
        problems.append("sealed hash does not match the sealed ids")
    return problems
