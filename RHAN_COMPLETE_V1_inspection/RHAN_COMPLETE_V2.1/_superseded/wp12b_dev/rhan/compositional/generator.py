"""RHAN toy generator: deterministic CPU-only procedural scenes.

This module is a small procedural generator written from scratch for RHAN.  It is
NOT CLEVR, Super-CLEVR, Kubric or any other benchmark, and it carries no
external licence.  Results on it say nothing about CLEVR or real images.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ..core.hashing import sha256_bytes, sha256_obj

TOY_COLORS = ("red", "blue", "green", "yellow", "purple", "orange")
TOY_SHAPES = ("cube", "sphere", "cylinder", "cone")
TOY_MATERIALS = ("matte", "shiny")
TOY_SIZES = ("small", "large")

RELATION_MARGIN = 0.10
DEFAULT_IMAGE_SIZE = 224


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


@dataclass
class ToyScene:
    scene_id: str
    group_id: str
    view_id: str
    objects: Tuple[ToyObject, ...]
    relations: Tuple[Any, ...]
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

        out = []
        for o in self.objects:
            out.append(FixtureObject(o.id, o.color, o.shape, o.material, o.size,
                                     (o.x + 1) / 2, (o.y + 1) / 2, o.scale))
        return tuple(out)

    def to_fixture_scene(self):
        from .fixture import FixtureRelation, FixtureScene

        rels = []
        for r in self.relations:
            pred = _map_predicate(getattr(r, "predicate", r[1] if isinstance(r, tuple) else str(r)))
            subj = getattr(r, "subject", r[0] if isinstance(r, tuple) else "")
            obj = getattr(r, "object", r[2] if isinstance(r, tuple) else "")
            rels.append(FixtureRelation(str(subj), pred, str(obj)))
        return FixtureScene(
            self.scene_id, "", self.to_fixture_objects(), tuple(rels),
            self.instance_ids, self.group_id,
        )


def _map_predicate(p: str) -> str:
    mapping = {"front_of": "above", "behind": "below", "left_of": "left_of",
               "right_of": "right_of", "front": "above", "back": "below"}
    return mapping.get(p, p)


def _all_combos() -> List[Tuple[str, str, str]]:
    return [(c, s, m) for c in TOY_COLORS for s in TOY_SHAPES for m in TOY_MATERIALS]


def combination_ladder(seed: int = 7, train_fractions: Sequence[float] = (0.8, 0.4, 0.2),
                      holdout_fraction: float = 0.2,
                      triples: Optional[Iterable[Tuple[str, str, str]]] = None) -> "CombinationLadder":
    pool = sorted(set(tuple(t) for t in (triples if triples is not None else _all_combos())))
    rng_rank = lambda v: hashlib.sha256(f"{int(seed)}:{v}".encode()).hexdigest()
    n_hold = max(1, int(round(len(pool) * float(holdout_fraction))))
    held = sorted(pool, key=lambda t: rng_rank("/".join(t)))[:n_hold]
    held_set = set(held)
    allowed = [t for t in pool if t not in held_set]
    rungs = []
    for f in train_fractions:
        k = max(1, int(round(len(allowed) * float(f))))
        ordered = sorted(allowed, key=lambda t: rng_rank("train:" + "/".join(t)))
        train_allowed = tuple(sorted(ordered[:k]))
        rung_hash = sha256_obj({"seed": seed, "fraction": f, "train": [list(t) for t in train_allowed],
                                "held": [list(t) for t in held]})
        rungs.append({
            "train_fraction": float(f),
            "fraction": float(f),
            "train_allowed": train_allowed,
            "train_allowed_combinations": train_allowed,
            "held_out": tuple(held),
            "held_out_combinations": tuple(held),
            "hash": rung_hash,
        })
    ladder_hash = sha256_obj({"seed": seed, "held": [list(t) for t in held],
                              "fractions": [float(f) for f in train_fractions]})
    return CombinationLadder(rungs, tuple(held), ladder_hash)


class CombinationLadder(list):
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
            if key in ("rungs",):
                return list(self)
            if key in ("train_allowed_sets",):
                return [r["train_allowed"] for r in self]
        return super().__getitem__(key)


def _sample_position(rng: random.Random) -> Tuple[float, float, float]:
    return (round(rng.uniform(-0.7, 0.7), 4), round(rng.uniform(-0.7, 0.7), 4), 0.0)


def _render_scene(objects: Sequence[ToyObject], size: int, rng: random.Random,
                   camera_jitter: Tuple[float, float] = (0.0, 0.0)) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    H = W = int(size)
    img = Image.new("RGB", (W, H), (235, 235, 240))
    id_img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    id_draw = ImageDraw.Draw(id_img)
    # shadow pass
    ordered = sorted(range(len(objects)), key=lambda i: objects[i].y)
    for idx in ordered:
        o = objects[idx]
        sx = int((o.x + 1) / 2 * W + camera_jitter[0])
        sy = int((1 - (o.y + 1) / 2) * H + camera_jitter[1])
        r = int(max(8, o.scale * (W / 3.0)))
        # shadow
        draw.ellipse([sx - r, sy - r // 3, sx + r, sy + r // 3], fill=(180, 180, 190))
    # objects back-to-front
    for idx in ordered:
        o = objects[idx]
        sx = int((o.x + 1) / 2 * W + camera_jitter[0])
        sy = int((1 - (o.y + 1) / 2) * H + camera_jitter[1])
        r = int(max(8, o.scale * (W / 3.0)))
        base_color = _color_rgb(o.color)
        if o.material == "shiny":
            fill = tuple(min(255, c + 30) for c in base_color)
        else:
            fill = tuple(max(0, c - 20) for c in base_color)
        iid = idx + 1
        if o.shape == "sphere":
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=iid)
            if o.material == "shiny":
                draw.ellipse([sx - r // 2, sy - r // 2, sx, sy], fill=(255, 255, 255))
        elif o.shape == "cube":
            draw.rectangle([sx - r, sy - r, sx + r, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.rectangle([sx - r, sy - r, sx + r, sy + r], fill=iid)
        elif o.shape == "cylinder":
            draw.rectangle([sx - r // 2, sy - r, sx + r // 2, sy + r], fill=fill, outline=(40, 40, 40))
            id_draw.rectangle([sx - r // 2, sy - r, sx + r // 2, sy + r], fill=iid)
            draw.ellipse([sx - r // 2, sy - r - r // 4, sx + r // 2, sy - r + r // 4], fill=fill, outline=(40, 40, 40))
        elif o.shape == "cone":
            draw.polygon([(sx, sy - r), (sx - r, sy + r), (sx + r, sy + r)], fill=fill, outline=(40, 40, 40))
            id_draw.polygon([(sx, sy - r), (sx - r, sy + r), (sx + r, sy + r)], fill=iid)
        if o.material == "shiny":
            draw.ellipse([sx - r // 3, sy - r + 2, sx, sy - r // 2], fill=(255, 255, 255))
    arr = np.asarray(img, dtype=np.uint8)
    id_arr = np.asarray(id_img, dtype=np.uint8)
    masks = {}
    for idx, o in enumerate(objects):
        m = (id_arr == (idx + 1))
        masks[o.id] = m
    return arr, masks


def _color_rgb(name: str) -> Tuple[int, int, int]:
    table = {
        "red": (220, 60, 60), "blue": (60, 90, 220), "green": (60, 180, 90),
        "yellow": (230, 210, 70), "purple": (150, 70, 200), "orange": (240, 150, 60),
    }
    return table.get(name, (128, 128, 128))


def _relations(objects: Sequence[ToyObject]) -> List[Tuple[str, str, str]]:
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
    return sorted(set(out))


def generate_toy_scenes(n_scenes: int = 4, allowed_combinations: Optional[Iterable[Tuple[str, str, str]]] = None,
                        seed: int = 7, image_size: int = DEFAULT_IMAGE_SIZE,
                        views_per_scene: Optional[int] = None,
                        n_objects_range: Tuple[int, int] = (2, 6)) -> List[ToyScene]:
    if allowed_combinations is None:
        allowed = _all_combos()
    else:
        allowed = [tuple(t) for t in allowed_combinations]
    if not allowed:
        raise ValueError("allowed_combinations is empty")
    rng = random.Random(int(seed))
    np_rng = np.random.default_rng(int(seed))
    scenes: List[ToyScene] = []
    base_count = max(1, int(n_scenes))
    for bi in range(base_count):
        n_obj = rng.randint(n_objects_range[0], n_objects_range[1])
        triples = [tuple(rng.choice(allowed)) for _ in range(n_obj)]
        objects: List[ToyObject] = []
        positions = []
        for j in range(n_obj):
            color, shape, material = triples[j]
            size = rng.choice(TOY_SIZES)
            x, y, z = _sample_position(rng)
            # avoid exact overlap
            scale = 0.18 if size == "small" else 0.30
            oid = f"o{j}"
            objects.append(ToyObject(oid, color, shape, material, size, x, y, z, scale))
            positions.append((x, y, z))
        rels = _relations(objects)
        # views
        if views_per_scene is None:
            n_views = rng.randint(3, 5)
        else:
            n_views = max(1, int(views_per_scene))
        group_id = f"group-{int(seed)}-{bi:04d}"
        instance_ids = (f"inst-{bi % 8}",)
        for vi in range(n_views):
            jitter = (rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0))
            img, masks = _render_scene(objects, image_size, rng, camera_jitter=jitter)
            sid = f"toy-{int(seed)}-{bi:04d}-v{vi}"
            attr_table = []
            for o in objects:
                attr_table.append({
                    "id": o.id, "color": o.color, "shape": o.shape, "material": o.material,
                    "size": o.size, "position": [(o.x + 1) / 2, (o.y + 1) / 2],
                    "position_3d": [o.x, o.y, o.z], "scale": o.scale,
                    "bbox": _bbox_from_mask(masks[o.id], image_size),
                    "centroid": _centroid_from_mask(masks[o.id], image_size),
                })
            scenes.append(ToyScene(
                scene_id=sid, group_id=group_id, view_id=f"v{vi}",
                objects=tuple(objects), relations=tuple(rels),
                instance_ids=instance_ids, image=img, masks=masks,
                positions_3d=tuple(positions), attribute_table=attr_table,
            ))
    return scenes


def _bbox_from_mask(m: np.ndarray, size: int) -> List[float]:
    ys, xs = np.where(m)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()) / size, float(ys.min()) / size,
            float(xs.max()) / size, float(ys.max()) / size]


def _centroid_from_mask(m: np.ndarray, size: int) -> List[float]:
    ys, xs = np.where(m)
    if len(xs) == 0:
        return [0.5, 0.5]
    return [float(xs.mean()) / size, float(ys.mean()) / size]


def generate_scenes(*a, **k):
    return generate_toy_scenes(*a, **k)


def scene_content_hash(scene: ToyScene) -> str:
    return sha256_bytes(scene.image.tobytes() + json.dumps(scene.attribute_table, sort_keys=True).encode())


def write_toy_scenes(scenes: Sequence[ToyScene], root: str | Path, *, split: str = "train",
                     image_dir: str = "images") -> Path:
    rootp = Path(root)
    (rootp / split).mkdir(parents=True, exist_ok=True)
    (rootp / image_dir).mkdir(parents=True, exist_ok=True)
    out = rootp / split / "scenes.jsonl"
    lines = []
    for sc in scenes:
        img_path = Path(image_dir) / f"{sc.scene_id}.png"
        full = rootp / img_path
        Image.fromarray(sc.image).save(full)
        for oid, m in sc.masks.items():
            Image.fromarray((m.astype(np.uint8) * 255)).save(rootp / image_dir / f"{sc.scene_id}__{oid}.png")
        record = {
            "scene_id": sc.scene_id,
            "split": split,
            "group_id": sc.group_id,
            "instance_id": sc.instance_ids[0] if sc.instance_ids else sc.scene_id,
            "objects": [
                {"id": o["id"], "attributes": {"color": o["color"], "shape": o["shape"],
                                                "material": o["material"], "size": o["size"]},
                 "position": o["position"], "scale": o["scale"]} for o in sc.attribute_table
            ],
            "relationships": [{"subject": r[0], "predicate": r[1], "object": r[2]} for r in sc.relations],
            "image_path": str(img_path),
            "mask_paths": {oid: str(Path(image_dir) / f"{sc.scene_id}__{oid}.png") for oid in sc.masks},
            "view_id": sc.view_id,
        }
        lines.append(json.dumps(record))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# Adapter compatibility helpers
def toy_scene_to_fixture(scenes):
    return [s.to_fixture_scene() for s in scenes]
