from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.hashing import sha256_obj
from ..core.provenance import SplitRole
from ..datasets.splits import stratified_partition, check_disjoint, partition_hash, indices_for
from .types import RefinementBatch, normalize_rights
from .control import now_iso


def _rows_from_spec(spec: Any) -> List[Dict[str, Any]]:
    if isinstance(spec, (list, tuple)):
        return [r if isinstance(r, dict) else {"id": r} for r in spec]
    if isinstance(spec, dict):
        if "rows" in spec:
            return list(spec["rows"])
        # maybe a path
        if "path" in spec:
            p = Path(spec["path"])
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        return data
                    if isinstance(data, dict) and "rows" in data:
                        return list(data["rows"])
                except Exception:
                    pass
        return [spec]
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and "rows" in data:
                    return list(data["rows"])
            except Exception:
                pass
        return [{"id": str(spec)}]
    return []


def make_batch(parent_dir: str | Path, batch_spec: Any, *, rights: Optional[str] = None,
               rows: Optional[Sequence[Dict[str, Any]]] = None, source: Optional[Dict[str, Any]] = None,
               salt: Optional[str] = None, fractions: Optional[Mapping] = None) -> RefinementBatch:
    from ..orchestration.context import RunLayout
    rl = RunLayout(parent_dir)
    run = rl.read_run() or {}
    pid = run.get("config_hash") or parent_dir
    # parent identity: try config hash; refinement uses run identity hash. Use parent_identity
    from .control import parent_identity
    pident = parent_identity(parent_dir)

    # sealed TEST ids from parent splits if present
    sealed_test_ids: set = set()
    sealed_test_hashes: set = set()
    splits_path = Path(parent_dir) / "splits.json"
    if splits_path.exists():
        try:
            sp = json.loads(splits_path.read_text(encoding="utf-8"))
            for key in ("TEST", "test"):
                if key in sp:
                    for item in sp[key]:
                        if isinstance(item, dict):
                            sealed_test_ids.add(item.get("sequence_id") or item.get("id") or item.get("image_id"))
                            if item.get("image_hash"):
                                sealed_test_hashes.add(item.get("image_hash"))
                        else:
                            sealed_test_ids.add(item)
        except Exception:
            pass
    # also check stages S0 manifest for splits
    try:
        s0 = rl.load_manifest("S0")
        if s0 and isinstance(s0.get("splits"), dict):
            for key in ("TEST", "test"):
                if key in s0["splits"]:
                    for item in s0["splits"][key]:
                        if isinstance(item, dict):
                            sealed_test_ids.add(item.get("sequence_id") or item.get("id"))
                        else:
                            sealed_test_ids.add(item)
    except Exception:
        pass

    if rows is None:
        rows = _rows_from_spec(batch_spec)

    # refuse sealed TEST overlap
    for r in rows:
        rid = r.get("sequence_id") or r.get("id") or r.get("image_id") or r.get("seq")
        rhash = r.get("image_hash") or r.get("hash")
        if rid is not None and rid in sealed_test_ids:
            raise ValueError(f"batch row {rid!r} is in parent sealed TEST: refused")
        if rhash is not None and rhash in sealed_test_hashes:
            raise ValueError(f"batch row hash {rhash!r} is in parent sealed TEST: refused")

    # rights tag
    if rights is None:
        # from batch_spec or rows
        rights = None
        if isinstance(batch_spec, dict):
            rights = batch_spec.get("rights") or batch_spec.get("rights_tag")
        if rights is None and rows:
            rights = rows[0].get("rights_tag") or rows[0].get("rights")
    rtag = normalize_rights(rights)

    # source
    if source is None:
        source = {}
        if isinstance(batch_spec, dict):
            source = {k: v for k, v in batch_spec.items() if k not in ("rows", "rights", "rights_tag")}
        source.setdefault("created", now_iso())

    # split
    # build seq_to_class
    seq_to_class: dict = {}
    for r in rows:
        seq = r.get("sequence_id") or r.get("seq") or r.get("id")
        cls = r.get("label") or r.get("class") or r.get("cls") or "unknown"
        if seq is not None:
            seq_to_class[str(seq)] = str(cls)
    if not seq_to_class:
        # fallback: each row is its own sequence
        for i, r in enumerate(rows):
            seq_to_class[f"row_{i}"] = str(r.get("label", "unknown"))
    if salt is None:
        bid = ""
        if isinstance(batch_spec, dict):
            bid = batch_spec.get("batch_id") or ""
        salt = "refine:" + (bid if bid else "batch")
    # ensure salt contains refine:
    if not str(salt).startswith("refine:"):
        salt = "refine:" + str(salt)
    frac = dict(fractions) if fractions else {"train": 0.6, "dev": 0.2, "calib": 0.2}
    # convert to SplitRole fractions? stratified_partition uses SplitRole. Use default fractions but subset roles.
    # We need TRAIN/CALIB/DEV only (no TEST). Build fractions with SplitRole.
    from ..core.provenance import SplitRole
    fmap = {}
    # map
    tr_f = frac.get("train", frac.get(SplitRole.TRAIN, 0.6))
    dev_f = frac.get("dev", frac.get(SplitRole.DEV, 0.2))
    cal_f = frac.get("calib", frac.get(SplitRole.CALIB, 0.2))
    fobj = {SplitRole.TRAIN: float(tr_f), SplitRole.DEV: float(dev_f), SplitRole.CALIB: float(cal_f)}
    parts = stratified_partition(seq_to_class, salt=salt, fractions=fobj)
    check_disjoint(parts)
    ph = partition_hash(parts)
    splits_out = {r.value: list(v) for r, v in parts.items()}

    # batch id
    batch_id_seed = {"dataset": source, "provenance": source, "rights": rtag, "rows_hash": sha256_obj(rows)}
    batch_id = sha256_obj(batch_id_seed)[:16]
    if isinstance(batch_spec, dict) and batch_spec.get("batch_id"):
        batch_id = str(batch_spec["batch_id"])

    content_hash = sha256_obj({
        "provenance": source, "rights": rtag, "rows": rows, "splits": splits_out,
    })

    return RefinementBatch(
        batch_id=batch_id,
        parent_run_identity=pident,
        source=source,
        rights_tag=rtag,
        rows=list(rows),
        splits=splits_out,
        salt=salt,
        fractions={k: float(v) for k, v in fobj.items()} if False else {"train": tr_f, "dev": dev_f, "calib": cal_f},
        partition_hash_value=ph,
        content_hash=content_hash,
    )
