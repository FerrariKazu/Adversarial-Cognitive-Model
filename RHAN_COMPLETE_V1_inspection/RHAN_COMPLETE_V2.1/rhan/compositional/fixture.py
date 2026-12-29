"""Generated compositional fixture for the G12 harness (mechanics only).

A scene has three objects with attributes (colour, shape, material, size) and a
simple 2-D geometry.  Ground-truth relations are computed from the geometry by
fixed rules.  Object-centric feature vectors are built from each object's
observable attributes and geometry only: they never read the ground-truth
relation list (checked by the harness).  The fixture exists to exercise the
G12 harness, the split builder and the relation head on a CPU; it is not a
benchmark and no number from it is evidence about any real system.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("cube", "sphere", "cylinder")
MATERIALS = ("metal", "rubber")
SIZES = ("small", "large")
PREDICATES = ("left_of", "right_of", "above", "below", "inside", "larger_than", "supports")

FEATURE_DIM = 16


@dataclass(frozen=True)
class FixtureObject:
    id: str
    color: str
    shape: str
    material: str
    size: str
    x: float
    y: float
    scale: float

    def attribute_triple(self) -> Tuple[str, str, str]:
        return (self.color, self.shape, self.material)


@dataclass(frozen=True)
class FixtureRelation:
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class FixtureScene:
    scene_id: str
    split: str
    objects: Tuple[FixtureObject, ...]
    relations: Tuple[FixtureRelation, ...]
    instance_ids: Tuple[str, ...] = ()
    group_id: str = ""          # a whole real-world capture (sequence); empty means the scene id is its own group

    @property
    def group(self) -> str:
        return self.group_id or self.scene_id

    @property
    def object_ids(self) -> Tuple[str, ...]:
        return tuple(o.id for o in self.objects)

    def object_combo_set(self) -> Tuple[Tuple[str, str, str], ...]:
        return tuple(sorted({o.attribute_triple() for o in self.objects}))


def all_attribute_triples() -> List[Tuple[str, str, str]]:
    return [(c, s, m) for c in COLORS for s in SHAPES for m in MATERIALS]


def _one_hot(value, domain) -> List[float]:
    return [1.0 if value == v else 0.0 for v in domain]


def scene_object_features(scene: FixtureScene, *, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Per-object feature vectors (N, FEATURE_DIM) from observable attributes and geometry.

    The relation list of ``scene`` is deliberately not read, so ground-truth
    scene-graph information cannot leak into the inference features.
    """
    rows = []
    for obj in scene.objects:
        row = (_one_hot(obj.color, COLORS) + _one_hot(obj.shape, SHAPES)
               + _one_hot(obj.material, MATERIALS) + _one_hot(obj.size, SIZES)
               + [float(obj.x), float(obj.y), float(obj.scale)])
        rows.append(row)
    f = np.asarray(rows, dtype=np.float32)
    if f.shape[1] < FEATURE_DIM:
        f = np.pad(f, ((0, 0), (0, FEATURE_DIM - f.shape[1])))
    elif f.shape[1] > FEATURE_DIM:
        f = f[:, :FEATURE_DIM]
    if noise > 0:
        rng = np.random.default_rng(int(seed) + 17)
        f = f + rng.normal(0.0, float(noise), size=f.shape).astype(np.float32)
    return f


def _relations(objects: Sequence[FixtureObject]) -> Tuple[FixtureRelation, ...]:
    out: List[FixtureRelation] = []
    for a in objects:
        for b in objects:
            if a.id == b.id:
                continue
            if a.x < b.x - 0.06:
                out.append(FixtureRelation(a.id, "left_of", b.id))
            if a.x > b.x + 0.06:
                out.append(FixtureRelation(a.id, "right_of", b.id))
            if a.y > b.y + 0.06:
                out.append(FixtureRelation(a.id, "above", b.id))
            if a.y < b.y - 0.06:
                out.append(FixtureRelation(a.id, "below", b.id))
            if a.scale > b.scale * 1.20:
                out.append(FixtureRelation(a.id, "larger_than", b.id))
            if a.scale < b.scale * 0.80 and abs(a.x - b.x) < 0.30 and abs(a.y - b.y) < 0.30:
                out.append(FixtureRelation(a.id, "inside", b.id))
            if a.y < b.y - 0.06 and abs(a.x - b.x) < 0.24 and b.scale >= a.scale:
                out.append(FixtureRelation(b.id, "supports", a.id))
    return tuple(sorted(set(out), key=lambda r: (r.subject, r.predicate, r.object)))


def generate_fixture_scenes(n_scenes: int = 64, held_out_combinations: Iterable[Tuple[str, str, str]] = (),
                            seed: int = 7) -> List[FixtureScene]:
    """Generate raw scenes (split labels are assigned later by the split builder).

    Some scenes contain no held-out combination, some contain one, and some
    contain two, so the combination-disjoint split builder has material for
    ``train``/``dev-in``, ``dev-comp-easy`` and ``dev-comp-hard``.
    """
    if n_scenes < 8:
        raise ValueError("n_scenes must be at least 8")
    held = {tuple(t) for t in held_out_combinations}
    allowed = [t for t in all_attribute_triples() if t not in held]
    if not allowed:
        raise ValueError("held_out_combinations covers every attribute combination")
    rng = random.Random(int(seed))
    scenes: List[FixtureScene] = []
    positions = ((0.24, 0.64), (0.62, 0.40), (0.46, 0.16))
    for idx in range(n_scenes):
        mode = idx % 10
        triples: List[Tuple[str, str, str]] = []
        if mode < 5 or not held:
            triples = [rng.choice(allowed) for _ in range(3)]
        elif mode < 7:
            triples = [rng.choice(sorted(held)), rng.choice(allowed), rng.choice(allowed)]
        elif mode < 9:
            chosen = rng.sample(sorted(held), k=min(2, len(held)))
            triples = [chosen[0], chosen[1 if len(chosen) > 1 else 0], rng.choice(allowed)]
        else:
            triples = [rng.choice(allowed) for _ in range(3)]
        objects: List[FixtureObject] = []
        for j, (color, shape, material) in enumerate(triples):
            size = rng.choice(SIZES)
            bx, by = positions[j]
            objects.append(FixtureObject(
                id=f"A{j}",
                color=color,
                shape=shape,
                material=material,
                size=size,
                x=round(min(0.95, max(0.05, bx + rng.uniform(-0.10, 0.10))), 4),
                y=round(min(0.95, max(0.05, by + rng.uniform(-0.10, 0.10))), 4),
                scale=0.28 if size == "small" else 0.46,
            ))
        scenes.append(FixtureScene(
            scene_id=f"fixture-{int(seed)}-{idx:04d}",
            split="",
            objects=tuple(objects),
            relations=_relations(objects),
            instance_ids=(f"inst-{idx % 6}",),
        ))
    return scenes
