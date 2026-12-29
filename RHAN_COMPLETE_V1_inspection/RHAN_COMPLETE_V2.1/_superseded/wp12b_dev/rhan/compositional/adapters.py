"""Initial local dataset adapters for G12: Super-CLEVR, MOVi-C and a reserved CLEVRTex slot.

These adapters READ local files only; they never download a dataset and never
touch the network.  The JSON schema is a normalized scene-graph export (one
JSON object per scene, either JSONL or a JSON list).  The mapping from an
official dataset release to this schema is an explicit export step that a
person performs after reading that dataset's terms; the adapters validate the
normalized records and reject leaks and malformed relations.

Dataset terms are NOT verified here (owner-reported licences are recorded, unverified).  ``DATASET_TERMS`` records that fact and
``UploadPolicy`` keeps derived uploads withheld for all three names.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.errors import DataAuditError
from .fixture import PREDICATES, FixtureObject, FixtureRelation, FixtureScene

DATASET_TERMS: Dict[str, Dict[str, Any]] = {
    # reported_license: stated by the project owner on 2026-12-23; NOT confirmed against the dataset pages (the Super-CLEVR and
    # MOVi pages the reviewer could read state no licence, and the CLEVRTex page could not be fetched).  Until the licence
    # text is checked at the source, reviewed stays False and derived uploads stay withheld.
    "superclevr": {"reviewed": False, "reported_license": "CC BY 4.0 (built on CLEVR generation code)", "attribution_required": True,
                   "note": "licence owner-reported, unverified at source; export mapping not validated on a real release"},
    "movic": {"reviewed": False, "reported_license": "CC BY 4.0 (data), Apache-2.0 (Kubric code)", "attribution_required": True,
              "note": "licence owner-reported, unverified at source; normalized multi-view export required"},
    "clevrtex": {"reviewed": False, "reported_license": "CC BY 4.0 (data), BSD-3-Clause (code)", "attribution_required": True,
                 "note": "licence owner-reported, unverified at source; reserved for a later robustness experiment"},
}

REQUIRED_ATTRIBUTES = ("color", "shape", "material", "size")
DEFAULT_SPLITS = ("train", "val", "test")


class SceneAdapterError(DataAuditError):
    """Malformed or inconsistent scene-graph record."""


class AdapterNotReady(NotImplementedError):
    """The adapter is reserved and not implemented yet."""


def terms_status(dataset: str) -> Dict[str, Any]:
    ds = str(dataset).lower()
    if ds not in DATASET_TERMS:
        raise SceneAdapterError(f"unknown G12 dataset {dataset!r}; known: {sorted(DATASET_TERMS)}")
    return dict(DATASET_TERMS[ds], dataset=ds)


def _candidate_files(root: Path, split: str) -> List[Path]:
    return [root / split / "scenes.jsonl", root / f"{split}.jsonl",
            root / split / "scenes.json", root / f"{split}_scenes.json"]


def _read_records(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        out = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise SceneAdapterError(f"{path}:{lineno}: invalid JSON ({e})") from e
            if not isinstance(obj, dict):
                raise SceneAdapterError(f"{path}:{lineno}: expected a JSON object")
            out.append(obj)
        return out
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise SceneAdapterError(f"{path}: invalid JSON ({e})") from e
    if not isinstance(obj, list) or not all(isinstance(r, dict) for r in obj):
        raise SceneAdapterError(f"{path}: expected a JSON list of scene objects")
    return obj


def _parse_scene(record: Dict[str, Any], split: str, source: str) -> FixtureScene:
    sid = record.get("scene_id")
    if not isinstance(sid, str) or not sid.strip():
        raise SceneAdapterError(f"{source}: scene_id must be a non-empty string")
    objs_raw = record.get("objects")
    if not isinstance(objs_raw, list) or not objs_raw:
        raise SceneAdapterError(f"{source} ({sid}): objects must be a non-empty list")
    objects: List[FixtureObject] = []
    for o in objs_raw:
        if not isinstance(o, dict) or not isinstance(o.get("id"), str) or not o["id"]:
            raise SceneAdapterError(f"{source} ({sid}): every object needs a non-empty string id")
        attrs = o.get("attributes")
        if isinstance(attrs, dict):
            missing = [k for k in REQUIRED_ATTRIBUTES if not isinstance(attrs.get(k), str) or not attrs[k]]
            if missing:
                raise SceneAdapterError(f"{source} ({sid}) object {o['id']}: missing attributes {missing}")
            values = {k: attrs[k] for k in REQUIRED_ATTRIBUTES}
        else:
            raise SceneAdapterError(f"{source} ({sid}) object {o['id']}: 'attributes' must be an object with {list(REQUIRED_ATTRIBUTES)}")
        pos = o.get("position")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            raise SceneAdapterError(f"{source} ({sid}) object {o['id']}: position must be [x, y]")
        try:
            x, y = float(pos[0]), float(pos[1])
            scale = float(o.get("scale", 0.35))
        except (TypeError, ValueError) as e:
            raise SceneAdapterError(f"{source} ({sid}) object {o['id']}: position/scale must be numeric") from e
        objects.append(FixtureObject(o["id"], values["color"], values["shape"], values["material"],
                                     values["size"], x, y, scale))
    ids = {o.id for o in objects}
    if len(ids) != len(objects):
        raise SceneAdapterError(f"{source} ({sid}): duplicate object id")
    rels_raw = record.get("relationships", [])
    if not isinstance(rels_raw, list):
        raise SceneAdapterError(f"{source} ({sid}): relationships must be a list")
    relations: List[FixtureRelation] = []
    for r in rels_raw:
        if not isinstance(r, dict) or not {"subject", "predicate", "object"} <= set(r):
            raise SceneAdapterError(f"{source} ({sid}): each relationship needs subject, predicate and object")
        if r["subject"] not in ids or r["object"] not in ids:
            raise SceneAdapterError(f"{source} ({sid}): relationship references a missing object: {r}")
        if r["predicate"] not in PREDICATES:
            raise SceneAdapterError(f"{source} ({sid}): unknown predicate {r['predicate']!r}; known: {list(PREDICATES)}")
        relations.append(FixtureRelation(str(r["subject"]), str(r["predicate"]), str(r["object"])))
    views = record.get("views")
    if views is not None:
        if not isinstance(views, list) or not views:
            raise SceneAdapterError(f"{source} ({sid}): views must be a non-empty list when present")
        view_ids = [v.get("view_id") if isinstance(v, dict) else v for v in views]
        if any(not isinstance(v, str) or not v for v in view_ids) or len(set(view_ids)) != len(view_ids):
            raise SceneAdapterError(f"{source} ({sid}): views need unique non-empty ids")
    inst = record.get("instance_ids")
    if inst is None:
        one = record.get("instance_id")
        inst = [str(one)] if one else [sid]
    if not isinstance(inst, list) or not all(isinstance(i, str) and i for i in inst):
        raise SceneAdapterError(f"{source} ({sid}): instance_ids must be a list of non-empty strings")
    group = record.get("group_id") or record.get("sequence_id") or ""
    if not isinstance(group, str):
        raise SceneAdapterError(f"{source} ({sid}): group_id / sequence_id must be a string")
    return FixtureScene(sid, split, tuple(objects), tuple(relations), tuple(inst), group)


def load_scene_records(dataset: str, root: str | Path, *, splits: Sequence[str] = DEFAULT_SPLITS) -> List[FixtureScene]:
    """Load normalized scene records for ``dataset`` from a local directory.

    Expected layout: ``<root>/<split>/scenes.jsonl`` or ``<root>/<split>.jsonl``
    (a JSON list in ``scenes.json`` / ``<split>_scenes.json`` is also accepted).
    """
    ds = str(dataset).lower()
    if ds not in DATASET_TERMS:
        raise SceneAdapterError(f"unknown G12 dataset {dataset!r}; known: {sorted(DATASET_TERMS)}")
    if ds == "clevrtex":
        raise AdapterNotReady("CLEVRTex is reserved for a later robustness experiment; no adapter is built yet")
    rootp = Path(root)
    if not rootp.is_dir():
        raise SceneAdapterError(f"dataset root does not exist or is not a directory: {rootp}")
    scenes: List[FixtureScene] = []
    found_any = False
    for split in splits:
        path = next((p for p in _candidate_files(rootp, str(split)) if p.is_file()), None)
        if path is None:
            continue
        found_any = True
        for rec in _read_records(path):
            scenes.append(_parse_scene(rec, str(split), str(path)))
    if not found_any:
        raise SceneAdapterError(f"no scene files for splits {list(splits)} under {rootp} "
                                "(expected <split>/scenes.jsonl or <split>.jsonl)")
    validate_scene_records(scenes)
    return scenes


def validate_scene_records(scenes: Sequence[FixtureScene]) -> Dict[str, Any]:
    """Validate scene-disjoint splits and well-formed relations; raise on a problem."""
    seen: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    for s in scenes:
        if not s.scene_id:
            raise SceneAdapterError("empty scene id")
        if s.scene_id in seen:
            raise SceneAdapterError(f"scene {s.scene_id!r} appears more than once (in splits {seen[s.scene_id]!r} and {s.split!r})")
        seen[s.scene_id] = s.split
        counts[s.split] = counts.get(s.split, 0) + 1
        ids = set(s.object_ids)
        if len(ids) != len(s.objects):
            raise SceneAdapterError(f"scene {s.scene_id!r}: duplicate object id")
        for r in s.relations:
            if r.subject not in ids or r.object not in ids:
                raise SceneAdapterError(f"scene {s.scene_id!r}: relation references a missing object")
            if r.predicate not in PREDICATES:
                raise SceneAdapterError(f"scene {s.scene_id!r}: unknown predicate {r.predicate!r}")
    return {"ok": True, "n_scenes": len(scenes), "by_split": counts}
