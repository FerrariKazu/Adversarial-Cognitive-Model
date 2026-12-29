"""RHAN controlled-combination toy generator (WP12b, off by default).

This is a small procedural generator written from scratch for RHAN.  It is
NOT CLEVR, Super-CLEVR, Kubric or any other benchmark and it carries no
external licence.  Everything it produces is GENERATED content: it must never
enter the evidence ledger and it is not evidence about any real image.

The generator is deterministic (Python ``random.Random`` + PIL rendering),
CPU-only, and returns RGB images, per-object masks, attribute tables and
relations.  ``write_toy_scenes`` writes the normalized JSONL scene schema read
by ``rhan.compositional.adapters``; extra fields (image path, mask paths, view
id, provenance) are ignored by the adapter.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ..core.hashing import sha256_bytes, sha256_obj
from ..core.seed import derive_seed

TOY_COLORS = ("red", "blue", "green", "yellow", "purple", "orange")
TOY_SHAPES = ("cube", "sphere", "cylinder", "cone")
TOY_MATERIALS = ("matte", "shiny")
TOY_SIZES = ("small", "large")

RELATION_TOKENS = ("left_of", "right_of", "above", "below")
QUESTION_TYPES = ("attribute", "relation")
RELATION_MARGIN = 0.10
DEFAULT_IMAGE_SIZE = 224
PROVENANCE_LABEL = "GENERATED"

# The toy draws depth-ordered shapes on a plane: larger y is nearer the top of
# the image ("front_of").  The adapter schema uses above/below, so fixture
# conversion and the JSONL writer map the two names.
_PREDICATE_MAP = {"front_of": "above", "behind": "below",
                  "left_of": "left_of", "right_of": "right_of",
                  "above": "above", "below": "below"}


@dataclass(frozen=True)
class ToyObject:
    id: str
    color: str
    shape: str
    material: str
    size: str
    x: float
    y: float
    z: float
    scale: float

    def attribute_triple(self) -> Tuple[str, str, str]:
        return (self.color, self.shape, self.material)

    def descriptor(self) -> Tuple[str, str]:
        return (self.color, self.shape)


@dataclass
class ToyScene:
    scene_id: str
    group_id: str
    view_id: str
    objects: Tuple[ToyObject, ...]
    relations: Tuple[Tuple[str, str, str], ...]
    instance_ids: Tuple[str, ...]
    image: np.ndarray
    masks: Dict[str, np.ndarray]
    positions_3d: Tuple[Tuple[float, float, float], ...]
    attribute_table: List[Dict[str, Any]]
    image_path: Optional[str] = None

    @property
    def group(self) -> str:
        return self.group_id or self.scene_id

    def to_fixture_objects(self):
        from .fixture import FixtureObject

        return tuple(FixtureObject(o.id, o.color, o.shape, o.material, o.size,
                                   (o.x + 1.0) / 2.0, (o.y + 1.0) / 2.0, float(o.scale))
                     for o in self.objects)

    def to_fixture_scene(self):
        from .fixture import FixtureRelation, FixtureScene

        rels = tuple(FixtureRelation(str(subj), _map_predicate(str(pred)), str(obj))
                     for subj, pred, obj in self.relations)
        return FixtureScene(self.scene_id, "", self.to_fixture_objects(), rels,
                            tuple(self.instance_ids), self.group_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id, "group_id": self.group_id, "view_id": self.view_id,
            "instance_ids": list(self.instance_ids),
            "objects": self.attribute_table,
            "relations": [list(r) for r in self.relations],
            "provenance": PROVENANCE_LABEL,
        }


def _map_predicate(predicate: str) -> str:
    if predicate not in _PREDICATE_MAP:
        raise ValueError(f"unknown toy predicate {predicate!r}")
    return _PREDICATE_MAP[predicate]


def _all_combos() -> List[Tuple[str, str, str]]:
    return [(c, s, m) for c in TOY_COLORS for s in TOY_SHAPES for m in TOY_MATERIALS]


def _validate_triple(t: Any) -> Tuple[str, str, str]:
    if not isinstance(t, (tuple, list)) or len(t) != 3:
        raise ValueError(f"combination must be a (color, shape, material) triple; got {t!r}")
    c, s, m = (str(t[0]), str(t[1]), str(t[2]))
    if c not in TOY_COLORS or s not in TOY_SHAPES or m not in TOY_MATERIALS:
        raise ValueError(f"combination {t!r} is outside the toy attribute vocabulary")
    return (c, s, m)


class CombinationLadder(list):
    """List of rung dicts plus keyed access and attributes (held_out, hash, rungs)."""

    def __init__(self, rungs, held_out, ladder_hash):
        super().__init__(rungs)
        self.held_out = tuple(held_out)
        self.held_out_combinations = tuple(held_out)
        self.hash = ladder_hash
        self.ladder_hash = ladder_hash

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ("held_out", "held_out_combinations", "held"):
                return self.held_out
            if key in ("hash", "ladder_hash"):
                return self.hash
            if key == "rungs":
                return list(self)
            if key == "train_allowed_sets":
                return [r["train_allowed"] for r in self]
        return super().__getitem__(key)


def combination_ladder(seed: int = 7, train_fractions: Sequence[float] = (0.8, 0.4, 0.2),
                       holdout_fraction: float = 0.2,
                       triples: Optional[Iterable[Tuple[str, str, str]]] = None,
                       pair_materials: bool = False) -> CombinationLadder:
    """Disjoint train-allowed / held-out combination sets for every training rung.

    All rungs share the same held-out set; each rung's allowed set is nested
    inside the previous one.  Hashes are recorded per rung and for the ladder.
    """
    raw = list(triples) if triples is not None else _all_combos()
    pool = sorted({_validate_triple(t) for t in raw})
    if len(pool) < 3:
        raise ValueError("combination pool is too small")
    if not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must be in (0, 1)")

    def rank(value: str) -> str:
        return hashlib.sha256(f"{int(seed)}:{value}".encode("utf-8")).hexdigest()

    pairs_held: List[Tuple[str, str]] = []
    if pair_materials:
        # Whole (colour, shape) pairs are held out or trained, so a material can never be
        # guessed from colour and shape: every trained pair appears with every material.
        pairs = sorted({(c, s) for c, s, _ in pool})
        by_pair = {p: [t for t in pool if (t[0], t[1]) == p] for p in pairs}
        n_hold = min(max(1, int(round(len(pairs) * float(holdout_fraction)))), len(pairs) - 1)
        pairs_held = sorted(pairs, key=lambda p: rank("/".join(p)))[:n_hold]
        held = [t for p in pairs_held for t in by_pair[p]]
        held_set = set(held)
        allowed = [t for t in pool if t not in held_set]
        order = _pair_front(sorted((p for p in pairs if p not in set(pairs_held)),
                                   key=lambda p: rank("train:" + "/".join(p))),
                            {c for c, _ in pairs}, {s for _, s in pairs})
        ordered = [t for p in order for t in by_pair[p]]
        fractions = [float(f) for f in train_fractions]
        if any(not 0.0 < f <= 1.0 for f in fractions):
            raise ValueError("train_fractions must be in (0, 1]")
    else:
        n_hold = max(1, int(round(len(pool) * float(holdout_fraction))))
        n_hold = min(n_hold, len(pool) - 1)
        held = sorted(pool, key=lambda t: rank("/".join(t)))[:n_hold]
        held_set = set(held)
        allowed = [t for t in pool if t not in held_set]
        ordered = sorted(allowed, key=lambda t: rank("train:" + "/".join(t)))
        fractions = [float(f) for f in train_fractions]
        for f in fractions:
            if not 0.0 < f <= 1.0:
                raise ValueError("train_fractions must be in (0, 1]")
        if fractions:
            k_min = min(max(1, min(len(ordered), int(round(len(ordered) * f)))) for f in fractions)
            ordered = _cover_prefix_order(ordered, k_min)
    rungs = []
    for fraction in train_fractions:
        f = float(fraction)
        if pair_materials:
            n_colors = len({c for c, _, _ in ordered})
            n_pairs = max(n_colors, int(round(len(order) * f)))     # at least one pair per colour
            k = sum(len(by_pair[p]) for p in order[:n_pairs])
        else:
            k = max(1, min(len(ordered), int(round(len(allowed) * f))))
        train_allowed = tuple(sorted(ordered[:k]))
        rung_hash = sha256_obj({"seed": int(seed), "fraction": f,
                                "train": [list(t) for t in train_allowed],
                                "held": [list(t) for t in held]})
        rungs.append({
            "train_fraction": f,
            "fraction": f,
            "train_allowed": train_allowed,
            "train_allowed_combinations": train_allowed,
            "held_out": tuple(held),
            "held_out_combinations": tuple(held),
            "hash": rung_hash,
        })
    ladder_hash = sha256_obj({"seed": int(seed), "held": [list(t) for t in held],
                              "fractions": [float(f) for f in train_fractions]})
    return CombinationLadder(rungs, tuple(held), ladder_hash)


def _attribute_values(triple: Tuple[str, str, str]) -> set:
    return {("color", triple[0]), ("shape", triple[1]), ("material", triple[2])}


def _cover_prefix_order(ordered: Sequence[Tuple[str, str, str]], k_min: int) -> List[Tuple[str, str, str]]:
    """Reorder allowed triples so the first ``k_min`` cover every sound attribute value.

    Fail closed with ``ValueError`` when no nested prefix of that size can cover all
    present colors, shapes and materials.
    """
    pool = list(ordered)
    required = {v for t in pool for v in _attribute_values(t)}
    covered: set = set()
    front: List[Tuple[str, str, str]] = []
    for triple in pool:
        if _attribute_values(triple) - covered:
            front.append(triple)
            covered.update(_attribute_values(triple))
            if covered >= required:
                break
    if covered < required:
        raise ValueError("combination pool cannot cover every attribute value")
    if len(front) > int(k_min):
        raise ValueError(f"cannot cover every attribute value inside the smallest rung ({len(front)} > {k_min} combinations)")
    rest = [t for t in pool if t not in set(front)]
    return front + rest


def _pair_front(pairs: Sequence[Tuple[str, str]], colors: Sequence[str],
                shapes: Sequence[str]) -> List[Tuple[str, str]]:
    """Reorder colour-shape pairs so the first ones hold every colour once and every shape."""
    options = [[p for p in pairs if p[0] == c] for c in sorted(colors)]
    for front in itertools.product(*options):               # earliest-ranked choice that works
        if {s for _, s in front} == set(shapes):
            return list(front) + [p for p in pairs if p not in set(front)]
    raise ValueError("colour-shape pairs cannot cover every colour and shape in the smallest rung")


def _sample_triples(rng: random.Random, allowed: Sequence[Tuple[str, str, str]],
                    held: Sequence[Tuple[str, str, str]], n_obj: int, mode: int,
                    target_relation: Optional[Tuple[Tuple[str, str, str], str, Tuple[str, str, str]]] = None
                    ) -> List[Tuple[str, str, str]]:
    """Pick ``n_obj`` triples with distinct (color, shape) descriptors for unambiguous questions."""
    chosen: List[Tuple[str, str, str]] = []
    used_desc: set = set()

    def take(candidates: Sequence[Tuple[str, str, str]]) -> bool:
        cand = [t for t in candidates if t not in chosen and (t[0], t[1]) not in used_desc]
        if not cand:
            return False
        pick = rng.choice(cand)
        chosen.append(pick)
        used_desc.add((pick[0], pick[1]))
        return True

    if target_relation is not None:
        a_combo, _pred, b_combo = target_relation
        a_combo, b_combo = _validate_triple(a_combo), _validate_triple(b_combo)
        allowed_set = set(allowed)
        if a_combo not in allowed_set or b_combo not in allowed_set:
            raise ValueError("target relation combinations must both be in the allowed pool")
        if (a_combo[0], a_combo[1]) == (b_combo[0], b_combo[1]):
            raise ValueError("target relation needs two distinct (color, shape) descriptors")
        if n_obj < 2:
            raise ValueError("n_obj must be at least 2 for a target relation")
        for combo in (a_combo, b_combo):
            chosen.append(combo)
            used_desc.add((combo[0], combo[1]))
        for _ in range(n_obj - len(chosen)):
            if not take(allowed):
                raise ValueError("not enough distinct (color, shape) descriptors for this scene")
        return chosen

    if not held:
        n_held = 0
    elif mode in (5, 6):
        n_held = 1
    elif mode in (7, 8):
        n_held = 2
    else:
        n_held = 0
    n_held = min(n_held, n_obj, len(held))
    held_sorted = sorted(set(held))
    for _ in range(n_held):
        if not take(held_sorted):
            break
    for _ in range(n_obj - len(chosen)):
        if not take(allowed):
            raise ValueError("not enough distinct (color, shape) descriptors for this scene")
    if len(chosen) != n_obj:
        raise ValueError("could not sample the requested number of objects")
    rng.shuffle(chosen)
    return chosen


def _required_center_distance(scale_a: float, scale_b: float) -> float:
    # objects have radius scale * (width / 3); normalized x/y half-width is 1.0
    return (2.0 * (float(scale_a) + float(scale_b)) / 3.0) * 1.08


def _sample_positions(rng: random.Random, scales: Sequence[float],
                      fixed: Optional[Dict[int, Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
    """Deterministic well-separated object positions so masks stay disjoint at DINOv2 scale."""
    pos: Dict[int, Tuple[float, float]] = dict(fixed or {})
    for i, s in enumerate(scales):
        if i in pos:
            continue
        for _ in range(400):
            x = round(rng.uniform(-0.62, 0.62), 4)
            y = round(rng.uniform(-0.62, 0.62), 4)
            if all((x - px) ** 2 + (y - py) ** 2 >= _required_center_distance(s, scales[j]) ** 2
                   for j, (px, py) in pos.items()):
                pos[i] = (x, y)
                break
        else:
            grid = [(-0.6, -0.6), (0.0, -0.6), (0.6, -0.6), (-0.6, 0.0), (0.0, 0.0), (0.6, 0.0),
                    (-0.6, 0.6), (0.0, 0.6), (0.6, 0.6)]
            for gx, gy in grid:
                if all((gx - px) ** 2 + (gy - py) ** 2 >= _required_center_distance(s, scales[j]) ** 2
                       for j, (px, py) in pos.items()):
                    pos[i] = (gx, gy)
                    break
            else:
                raise ValueError("could not place all toy objects without overlap at this image scale")
    return [pos[i] for i in range(len(scales))]


def _relations(objects: Sequence[ToyObject]) -> Tuple[Tuple[str, str, str], ...]:
    out = []
    for a in objects:
        for b in objects:
            if a.id == b.id:
                continue
            if a.x < b.x - RELATION_MARGIN:
                out.append((a.id, "left_of", b.id))
            if a.x > b.x + RELATION_MARGIN:
                out.append((a.id, "right_of", b.id))
            if a.y > b.y + RELATION_MARGIN:
                out.append((a.id, "front_of", b.id))
            if a.y < b.y - RELATION_MARGIN:
                out.append((a.id, "behind", b.id))
    return tuple(sorted(set(out)))


def _color_rgb(name: str) -> Tuple[int, int, int]:
    table = {
        "red": (220, 60, 60), "blue": (60, 90, 220), "green": (60, 180, 90),
        "yellow": (230, 210, 70), "purple": (150, 70, 200), "orange": (240, 150, 60),
    }
    return table.get(name, (128, 128, 128))


def _render_scene(objects: Sequence[ToyObject], size: int,
                   camera_jitter: Tuple[float, float] = (0.0, 0.0)) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    width = height = int(size)
    img = Image.new("RGB", (width, height), (235, 235, 240))
    id_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    id_draw = ImageDraw.Draw(id_img)
    ordered = sorted(range(len(objects)), key=lambda i: (objects[i].y, objects[i].x))
    for idx in ordered:
        o = objects[idx]
        sx = int((o.x + 1.0) / 2.0 * width + camera_jitter[0])
        sy = int((1.0 - (o.y + 1.0) / 2.0) * height + camera_jitter[1])
        r = int(max(4, o.scale * (width / 3.0)))
        if o.shape in ("sphere", "cube"):
            draw.ellipse([sx - r, sy - r // 3, sx + r, sy + r // 3], fill=(180, 180, 190))
    for idx in ordered:
        o = objects[idx]
        sx = int((o.x + 1.0) / 2.0 * width + camera_jitter[0])
        sy = int((1.0 - (o.y + 1.0) / 2.0) * height + camera_jitter[1])
        r = int(max(4, o.scale * (width / 3.0)))
        base = _color_rgb(o.color)
        fill = tuple(min(255, c + 30) for c in base) if o.material == "shiny" else \
            tuple(max(0, c - 20) for c in base)
        iid = idx + 1
        if o.shape == "sphere":
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=iid)
        elif o.shape == "cube":
            draw.rectangle([sx - r, sy - r, sx + r, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.rectangle([sx - r, sy - r, sx + r, sy + r], fill=iid)
        elif o.shape == "cylinder":
            draw.rectangle([sx - r // 2, sy - r, sx + r // 2, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.rectangle([sx - r // 2, sy - r, sx + r // 2, sy + r], fill=iid)
            draw.ellipse([sx - r // 2, sy - r - r // 4, sx + r // 2, sy - r + r // 4],
                         fill=fill, outline=(40, 40, 40))
        elif o.shape == "cone":
            draw.polygon([(sx, sy - r), (sx - r, sy + r), (sx + r, sy + r)], fill=fill, outline=(40, 40, 40))
            id_draw.polygon([(sx, sy - r), (sx - r, sy + r), (sx + r, sy + r)], fill=iid)
        else:  # pragma: no cover - vocabulary is closed
            raise ValueError(f"unknown toy shape {o.shape!r}")
        if o.material == "shiny":
            draw.ellipse([sx - r // 3, sy - r + 2, sx, sy - r // 2], fill=(255, 255, 255))
    arr = np.asarray(img, dtype=np.uint8)
    id_arr = np.asarray(id_img, dtype=np.uint8)
    masks = {o.id: (id_arr == (idx + 1)) for idx, o in enumerate(objects)}
    return arr, masks


def _bbox_from_mask(mask: np.ndarray, size: int) -> List[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()) / size, float(ys.min()) / size,
            float(xs.max()) / size, float(ys.max()) / size]


def _centroid_from_mask(mask: np.ndarray, size: int) -> List[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0.5, 0.5]
    return [float(xs.mean()) / size, float(ys.mean()) / size]


def generate_toy_scenes(n_scenes: int = 4,
                        allowed_combinations: Optional[Iterable[Tuple[str, str, str]]] = None,
                        seed: int = 7, image_size: int = DEFAULT_IMAGE_SIZE,
                        views_per_scene: Optional[int] = None,
                        n_objects_range: Tuple[int, int] = (2, 6),
                        held_out_combinations: Iterable[Tuple[str, str, str]] = (),
                        instance_prefix: str = "inst",
                        target_relation: Optional[Tuple[Tuple[str, str, str], str, Tuple[str, str, str]]] = None
                        ) -> List[ToyScene]:
    """Generate deterministic toy multi-view scenes (base groups times views).

    When ``held_out_combinations`` is empty every object uses an allowed
    combination.  Otherwise groups are mixed deterministically (``bi % 10``):
    0-4 and 9 allowed-only, 5-6 exactly one held-out combination, 7-8 two
    distinct held-out combinations.  This gives the split builder material for
    allowed, easy and hard partitions without leaking held-out combinations
    into allowed-only groups.
    """
    n_base = int(n_scenes)
    if n_base < 1:
        raise ValueError("n_scenes must be at least 1")
    lo, hi = int(n_objects_range[0]), int(n_objects_range[1])
    if lo < 1 or hi < lo:
        raise ValueError("n_objects_range must satisfy 1 <= low <= high")
    if int(image_size) < 16:
        raise ValueError("image_size must be at least 16")
    pool = [_validate_triple(t) for t in (allowed_combinations if allowed_combinations is not None else _all_combos())]
    held_sorted = sorted({_validate_triple(t) for t in held_out_combinations})
    held_set = set(held_sorted)
    if held_sorted and allowed_combinations is not None:
        leak = [t for t in pool if t in held_set]
        if leak:
            raise ValueError(f"allowed_combinations must not contain held-out combinations: {leak[:3]}")
    if allowed_combinations is None:
        pool = [t for t in pool if t not in held_set]
    pool = sorted(set(pool))
    if not pool:
        raise ValueError("allowed combination pool is empty")

    if target_relation is not None:
        a_c, pred, b_c = target_relation
        _validate_triple(a_c)
        _validate_triple(b_c)
        if pred not in ("left_of", "right_of", "above", "below"):
            raise ValueError(f"target_relation predicate must be a fixture predicate; got {pred!r}")

    rng = random.Random(int(seed))
    scenes: List[ToyScene] = []
    for bi in range(n_base):
        n_obj = rng.randint(lo, hi)
        mode = bi % 10 if held_sorted else 0
        triples = _sample_triples(rng, pool, held_sorted, n_obj, mode, target_relation=target_relation)
        sizes = [rng.choice(TOY_SIZES) for _ in range(len(triples))]
        scales = [0.30 if s == "small" else 0.40 for s in sizes]
        fixed: Dict[int, Tuple[float, float]] = {}
        if target_relation is not None:
            pred = target_relation[1]
            if pred == "left_of":
                fixed = {0: (-0.5, 0.0), 1: (0.5, 0.0)}
            elif pred == "right_of":
                fixed = {0: (0.5, 0.0), 1: (-0.5, 0.0)}
            elif pred == "above":
                fixed = {0: (0.0, 0.5), 1: (0.0, -0.5)}
            else:  # below
                fixed = {0: (0.0, -0.5), 1: (0.0, 0.5)}
        positions_xy = _sample_positions(rng, scales, fixed=fixed)
        objects: List[ToyObject] = []
        for j, (color, shape, material) in enumerate(triples):
            x, y = positions_xy[j]
            objects.append(ToyObject(f"o{j}", color, shape, material, sizes[j], x, y, 0.0, scales[j]))
        rels = _relations(objects)
        n_views = rng.randint(3, 5) if views_per_scene is None else max(1, int(views_per_scene))
        group_id = f"group-{int(seed)}-{bi:04d}"
        instance_ids = (f"{instance_prefix}-{bi % 6}",)
        positions = tuple((o.x, o.y, o.z) for o in objects)
        for vi in range(n_views):
            jitter = (rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0))
            img, masks = _render_scene(objects, int(image_size), camera_jitter=jitter)
            sid = f"toy-{int(seed)}-{bi:04d}-v{vi}"
            attr_table = []
            for o in objects:
                attr_table.append({
                    "id": o.id, "color": o.color, "shape": o.shape, "material": o.material,
                    "size": o.size, "position": [(o.x + 1.0) / 2.0, (o.y + 1.0) / 2.0],
                    "position_3d": [o.x, o.y, o.z], "scale": float(o.scale),
                    "bbox": _bbox_from_mask(masks[o.id], int(image_size)),
                    "centroid": _centroid_from_mask(masks[o.id], int(image_size)),
                })
            scenes.append(ToyScene(scene_id=sid, group_id=group_id, view_id=f"v{vi}",
                                   objects=tuple(objects), relations=rels, instance_ids=instance_ids,
                                   image=img, masks=masks, positions_3d=positions,
                                   attribute_table=attr_table))
    return scenes


def generate_scenes(*args, **kwargs) -> List[ToyScene]:
    return generate_toy_scenes(*args, **kwargs)


def scene_content_hash(scene: ToyScene) -> str:
    return sha256_bytes(scene.image.tobytes() + json.dumps(scene.attribute_table, sort_keys=True).encode("utf-8"))


def write_toy_scenes(scenes: Sequence[ToyScene], root: str | Path, *, split: str = "train",
                     image_dir: str = "images") -> Path:
    """Write scenes as PNG images/masks and an adapter-compatible JSONL file.

    Every record carries ``"provenance": "GENERATED"``.  Relations are mapped to
    the canonical adapter predicates so the output round-trips through
    ``rhan.compositional.adapters.load_scene_records``.
    """
    rootp = Path(root)
    (rootp / split).mkdir(parents=True, exist_ok=True)
    img_root = rootp / image_dir
    img_root.mkdir(parents=True, exist_ok=True)
    out = rootp / split / "scenes.jsonl"
    lines = []
    for sc in scenes:
        img_rel = Path(image_dir) / f"{sc.scene_id}.png"
        Image.fromarray(sc.image).save(rootp / img_rel)
        mask_paths = {}
        for o in sc.objects:
            mrel = Path(image_dir) / f"{sc.scene_id}__{o.id}.png"
            Image.fromarray((sc.masks[o.id].astype(np.uint8) * 255)).save(rootp / mrel)
            mask_paths[o.id] = mrel.as_posix()
        record = {
            "scene_id": sc.scene_id,
            "split": split,
            "group_id": sc.group_id,
            "instance_id": sc.instance_ids[0] if sc.instance_ids else sc.scene_id,
            "objects": [
                {"id": o.id,
                 "attributes": {"color": o.color, "shape": o.shape, "material": o.material, "size": o.size},
                 "position": [round((o.x + 1.0) / 2.0, 6), round((o.y + 1.0) / 2.0, 6)],
                 "scale": float(o.scale)} for o in sc.objects
            ],
            "relationships": [
                {"subject": r[0], "predicate": _map_predicate(r[1]), "object": r[2]} for r in sc.relations
            ],
            "image_path": img_rel.as_posix(),
            "mask_paths": mask_paths,
            "view_id": sc.view_id,
            "provenance": PROVENANCE_LABEL,
        }
        lines.append(json.dumps(record, sort_keys=True))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def toy_scene_to_fixture(scenes: Sequence[ToyScene]):
    return [s.to_fixture_scene() for s in scenes]


# --------------------------------------------------------------------------------------------------------------- toy task
def question_vocab() -> List[str]:
    return [*TOY_COLORS, *TOY_SHAPES, *TOY_MATERIALS, *RELATION_TOKENS, *QUESTION_TYPES]


def encode_question(text: str) -> np.ndarray:
    vocab = question_vocab()
    index = {token: i for i, token in enumerate(vocab)}
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in str(text).lower().split():
        if token in index:
            vec[index[token]] = 1.0
    return vec


def _relation_holds(a: ToyObject, b: ToyObject, predicate: str) -> bool:
    if predicate == "left_of":
        return a.x < b.x - RELATION_MARGIN
    if predicate == "right_of":
        return a.x > b.x + RELATION_MARGIN
    if predicate == "above":
        return a.y > b.y + RELATION_MARGIN
    if predicate == "below":
        return a.y < b.y - RELATION_MARGIN
    raise ValueError(f"unknown relation {predicate!r}")


def answer_question(scene: ToyScene, text: str) -> int:
    """Analytic ground-truth answer to a toy question (about present objects only)."""
    toks = str(text).strip().lower().split()
    if not toks:
        raise ValueError("empty question")
    kind = toks[0]
    objects = list(scene.objects)
    if kind == "attribute":
        # attribute is the <color> <shape> <material>
        if len(toks) != 6 or toks[1:3] != ["is", "the"]:
            raise ValueError(f"malformed attribute question: {text!r}")
        color, shape, material = toks[3], toks[4], toks[5]
        if color not in TOY_COLORS or shape not in TOY_SHAPES or material not in TOY_MATERIALS:
            raise ValueError(f"question uses a token outside the toy vocabulary: {text!r}")
        matches = [o for o in objects if o.color == color and o.shape == shape]
        if len(matches) != 1:
            raise ValueError(f"attribute question must name exactly one present object: {text!r}")
        return int(matches[0].material == material)
    if kind == "relation":
        # relation is the <c1> <s1> <predicate> the <c2> <s2>
        if len(toks) != 9 or toks[1:3] != ["is", "the"] or toks[6] != "the":
            raise ValueError(f"malformed relation question: {text!r}")
        c1, s1, pred, c2, s2 = toks[3], toks[4], toks[5], toks[7], toks[8]
        if c1 not in TOY_COLORS or s1 not in TOY_SHAPES or c2 not in TOY_COLORS or s2 not in TOY_SHAPES:
            raise ValueError(f"question uses a token outside the toy vocabulary: {text!r}")
        if pred not in RELATION_TOKENS:
            raise ValueError(f"question uses an unknown relation: {pred!r}")
        a = [o for o in objects if o.color == c1 and o.shape == s1]
        b = [o for o in objects if o.color == c2 and o.shape == s2]
        if len(a) != 1 or len(b) != 1:
            raise ValueError(f"relation question must name two present objects: {text!r}")
        if a[0].id == b[0].id:
            raise ValueError(f"relation question needs two distinct objects: {text!r}")
        return int(_relation_holds(a[0], b[0], pred))
    raise ValueError(f"unknown question type {kind!r}")


def generate_questions(scene: ToyScene) -> List[Tuple[str, int]]:
    """Deterministic, balanced toy questions about present objects, with analytic labels."""
    objects = list(scene.objects)
    if not objects:
        return []
    rng = random.Random(derive_seed("toy-questions", scene.scene_id))
    out: List[Tuple[str, int]] = []
    seen: set = set()

    def add(text: str) -> None:
        if text in seen:
            return
        seen.add(text)
        out.append((text, int(answer_question(scene, text))))

    attempts = 0
    while sum(1 for t, _ in out if t.startswith("attribute ")) < 2 and attempts < 20:
        o = rng.choice(objects)
        material = rng.choice(TOY_MATERIALS)
        add(f"attribute is the {o.color} {o.shape} {material}")
        attempts += 1
    attempts = 0
    while len(objects) >= 2 and sum(1 for t, _ in out if t.startswith("relation ")) < 2 and attempts < 30:
        a, b = rng.sample(objects, 2)
        pred = rng.choice(RELATION_TOKENS)
        add(f"relation is the {a.color} {a.shape} {pred} the {b.color} {b.shape}")
        attempts += 1
    return out
