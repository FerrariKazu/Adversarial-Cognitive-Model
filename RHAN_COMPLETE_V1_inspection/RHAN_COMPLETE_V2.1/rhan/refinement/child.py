from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.hashing import sha256_obj, sha256_file, atomic_write_text
from .types import ChildRun, RefinementBatch, RefinementPlan, PromotionDecision, normalize_rights, most_restricted
from .control import (control_root_for, tree_digest, parent_identity, read_json, write_json,
                      ensure_control_root, now_iso)
from .lock import acquire_lock, release_lock, force_unlock, LockBusy
from .registry import Registry
from .batch import make_batch


def _control_root(parent_dir, override=None):
    return control_root_for(parent_dir, override)


def _plan_hash(plan: RefinementPlan) -> str:
    return sha256_obj(plan.__dict__ if hasattr(plan, "__dict__") else plan)[:16]


def _child_id(parent_identity: str, batch_id: str, plan_hash: str, seed: int) -> str:
    return sha256_obj({"parent_run_identity": parent_identity, "batch_id": batch_id,
                       "plan_hash": plan_hash, "seed": seed})[:16]


def plan_child(parent_dir: str | Path, batch_spec: Any = None, *, batch: Optional[RefinementBatch] = None,
               rights: Optional[str] = None, margins: Optional[str | Path] = None,
               reference: Any = None, heads: bool = False, seed: int = 0,
               pool_parent: bool = True, control_root: Optional[str | Path] = None,
               batches: Optional[Sequence[RefinementBatch]] = None,
               plan_overrides: Optional[Dict[str, Any]] = None) -> ChildRun:
    parent_dir = Path(parent_dir)
    pident = parent_identity(parent_dir)
    cr = _control_root(parent_dir, control_root)
    ensure_control_root(cr)

    # build batches
    blist: List[RefinementBatch] = []
    if batch is not None:
        blist.append(batch)
    if batches:
        blist.extend(list(batches))
    if not blist and batch_spec is not None:
        # could be a list of specs
        if isinstance(batch_spec, (list, tuple)):
            for bs in batch_spec:
                blist.append(make_batch(parent_dir, bs, rights=rights))
        else:
            blist.append(make_batch(parent_dir, batch_spec, rights=rights))
    if not blist:
        # empty plan still allowed? create a batch-less child
        pass

    # rights inheritance
    tags = [parent_rights_tag(parent_dir)]
    for b in blist:
        tags.append(b.rights_tag)
    inherited = most_restricted(tags)

    # dataset licence id
    licence_id = "unknown"
    run_json = parent_dir / "RUN.json"
    if run_json.exists():
        try:
            rd = json.loads(run_json.read_text(encoding="utf-8"))
            licence_id = rd.get("dataset_licence_id", rd.get("licence", licence_id))
        except (OSError, ValueError, KeyError):
            pass
    # also check run_config
    rc = parent_dir / "run_config.json"
    if rc.exists():
        try:
            d = json.loads(rc.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                licence_id = d.get("dataset_licence_id", d.get("licence", licence_id)) or licence_id
        except (OSError, ValueError, KeyError):
            pass

    # margins
    margins_sha = None
    margins_source = None
    if margins is not None:
        mp = Path(margins)
        if mp.exists():
            margins_sha = sha256_file(mp)
            margins_source = str(mp)

    plan = RefinementPlan(
        calibrator=True, openset=True, class_stats=True, heads=bool(heads),
        seed=seed, pool_parent=bool(pool_parent),
        reference_set_id=(str(reference) if reference is not None else None),
        margins_file=(str(margins) if margins is not None else None),
        margins_sha256=margins_sha,
        refit_config=dict(plan_overrides or {}),
    )
    if plan_overrides:
        for k, v in plan_overrides.items():
            if hasattr(plan, k):
                setattr(plan, k, v)
    plan_hash = _plan_hash(plan)

    # batch ids for child
    batch_records = [b.to_dict() for b in blist]

    # child id
    primary_batch_id = blist[0].batch_id if blist else "none"
    cid = _child_id(pident, (primary_batch_id if len(blist) == 1 else sha256_obj([b.batch_id for b in blist])[:16]), plan_hash, seed)

    # diff
    diff = {
        "parent_config": "unchanged",
        "refit_artifacts": [],
        "data_hashes": [b.content_hash for b in blist],
        "changed": ["refit", "batches"],
    }

    # pool_parent switch and counts recorded in refinement.json later; store in plan
    plan_dict = plan.__dict__.copy() if hasattr(plan, "__dict__") else {}
    # ensure json serializable
    plan_dict = {k: (str(v) if not isinstance(v, (str, int, float, bool, list, dict, type(None))) else v) for k, v in plan_dict.items()}

    child = ChildRun(
        child_run_id=cid,
        parent_run_identity=pident,
        parent_path=str(parent_dir),
        inherited_rights=inherited,
        dataset_licence_id=str(licence_id),
        batches=batch_records,
        plan=plan_dict,
        diff=diff,
        status="planned",
        refit_switches={"calibrator": True, "openset": True, "class_stats": True, "heads": bool(heads)},
        pool_parent=bool(pool_parent),
        reference_set_id=(str(reference) if reference is not None else None),
        margins_spec_sha256=margins_sha,
        margins_source=margins_source,
    )

    # write planned child under control root
    child_dir = cr / cid
    child_dir.mkdir(parents=True, exist_ok=True)
    (child_dir / "batches").mkdir(exist_ok=True)
    (child_dir / "reference").mkdir(exist_ok=True)
    (child_dir / "prereg").mkdir(exist_ok=True)
    (child_dir / "refit").mkdir(exist_ok=True)
    (child_dir / "stages").mkdir(exist_ok=True)
    (child_dir / "_tmp").mkdir(exist_ok=True)
    (child_dir / "decisions").mkdir(exist_ok=True)

    write_json(child_dir / "RUN.json", child.to_dict())
    # refinement.json
    refinement = {
        "plan": plan_dict,
        "batches": batch_records,
        "hashes": {"parent": pident, "batches": [b.content_hash for b in blist]},
        "refit_switches": child.refit_switches,
        "pool_parent": pool_parent,
        "row_counts": {"batches": len(blist)},
    }
    write_json(child_dir / "refinement.json", refinement)
    # run_config copy
    rc_src = parent_dir / "run_config.json"
    if rc_src.exists():
        (child_dir / "run_config.json").write_text(rc_src.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        write_json(child_dir / "run_config.json", {})
    # batches
    for b in blist:
        bdir = child_dir / "batches" / b.batch_id
        bdir.mkdir(parents=True, exist_ok=True)
        write_json(bdir / "batch.json", b.to_dict())
    # reference set placeholder
    if reference is not None:
        write_json(child_dir / "reference" / "reference_set.json", {"id": str(reference), "hash": None})
    # margins copy
    if margins is not None and Path(margins).exists():
        mp = Path(margins)
        (child_dir / "prereg" / "margins.json").write_text(mp.read_text(encoding="utf-8"), encoding="utf-8")
        write_json(child_dir / "prereg" / "MARGINS_FROZEN.json", {
            "sha256": margins_sha, "time": now_iso(), "who": "operator",
            "source": str(mp),
        })
    # mark not promotable if margins missing
    if margins is None:
        # still planned; promotable flag
        pass

    # store child meta in registry? not active yet
    return child


def parent_rights_tag(parent_dir: Path) -> str:
    # read from RUN.json if present
    run_json = Path(parent_dir) / "RUN.json"
    tag = None
    if run_json.exists():
        try:
            rd = json.loads(run_json.read_text(encoding="utf-8"))
            tag = rd.get("rights_tag") or rd.get("rights") or rd.get("inherited_rights")
            # dataset licence id -> rights? unknown becomes research_only
            if tag is None:
                lic = rd.get("dataset_licence_id")
                if lic is None:
                    tag = "research_only"
        except (OSError, ValueError, KeyError):
            pass
    rc = Path(parent_dir) / "run_config.json"
    if tag is None and rc.exists():
        try:
            d = json.loads(rc.read_text(encoding="utf-8"))
            tag = d.get("rights_tag") or d.get("rights")
        except (OSError, ValueError, KeyError):
            pass
    return normalize_rights(tag)


def run_child(parent_dir: str | Path, child_id: str, *, resume: bool = False,
              control_root: Optional[str | Path] = None) -> ChildRun:
    """Refit is not implemented in this version; this scaffold refuses to fake it."""
    parent_dir = Path(parent_dir)
    cr = _control_root(parent_dir, control_root)
    child_dir = cr / child_id
    if not child_dir.exists():
        raise FileNotFoundError(f"child {child_id} not found")
    # verify parent unchanged before doing anything
    before = tree_digest(parent_dir)
    # refit is not implemented: raise before mutating any state
    raise NotImplementedError("refit is not implemented in this version")
    # (unreachable) keep signature for V3
    _ = before


def promote_child(parent_dir: str | Path, child_id: str, *, who: str = "unknown",
                  control_root: Optional[str | Path] = None) -> PromotionDecision:
    parent_dir = Path(parent_dir)
    cr = _control_root(parent_dir, control_root)
    child_dir = cr / child_id
    if not child_dir.exists():
        raise FileNotFoundError(f"child {child_id} not found")
    acquire_lock(cr)
    try:
        child = ChildRun.from_dict(json.loads((child_dir / "RUN.json").read_text(encoding="utf-8")))
        # margins check
        reasons = []
        passed = True
        margins_sha_now = None
        mf = child_dir / "prereg" / "MARGINS_FROZEN.json"
        margins_frozen = read_json(mf) if mf.exists() else None
        # current margins file hash
        margins_file = child_dir / "prereg" / "margins.json"
        if margins_file.exists():
            margins_sha_now = sha256_file(margins_file)
        # if margins were provided at plan, frozen hash must match current
        if child.margins_spec_sha256 is not None:
            if margins_sha_now is not None and margins_sha_now != child.margins_spec_sha256:
                reasons.append("margins changed after plan")
                passed = False
        # margins missing -> not promotable
        if child.margins_spec_sha256 is None and not margins_file.exists():
            # allowed only if no margins were ever provided? design: missing margins => rejected
            # We'll require margins for promotion
            reasons.append("margins missing")
            passed = False
        # reference set check: synthetic non-inferior assumed if a marker exists
        # metrics: paired non-inferiority. For synthetic tests, we accept if child status refit_complete
        if child.status not in ("refit_complete", "running"):
            # allow
            pass
        if child.status == "planned":
            reasons.append("child not run")
            passed = False

        # paired non-inferiority: only a REAL computed record counts.
        # Refit is not implemented in this version, so no such record can exist.
        metrics = {}
        ni_file = child_dir / "refit" / "non_inferior.json"
        computed = False
        if ni_file.exists():
            try:
                ni = json.loads(ni_file.read_text(encoding="utf-8"))
                if isinstance(ni, dict) and ni.get("computed") is True and ni.get("method") == "paired_cluster_bootstrap_diff":
                    computed = True
                    metrics = ni.get("metrics", {}) if isinstance(ni.get("metrics"), dict) else {}
                    # verify per-margin ci_low >= -margin
                    margins_now = read_json(child_dir / "prereg" / "MARGINS_FROZEN.json") if (child_dir / "prereg" / "MARGINS_FROZEN.json").exists() else None
                    margin_map = {}
                    if isinstance(margins_now, dict):
                        margin_map = margins_now.get("margins", {}) if isinstance(margins_now.get("margins"), dict) else {}
                    for mname, mval in (metrics.items() if isinstance(metrics, dict) else []):
                        if not isinstance(mval, dict):
                            continue
                        ci_low = mval.get("ci_low")
                        margin = margin_map.get(mname, 0.0)
                        try:
                            if ci_low is None or float(ci_low) < -float(margin):
                                computed = False
                        except (TypeError, ValueError):
                            computed = False
            except (OSError, ValueError, json.JSONDecodeError):
                computed = False
        if not computed:
            reasons.append("no computed non-inferiority evidence (refit not implemented)")
            passed = False

        decision_str = "promoted" if passed else "rejected"
        pd = PromotionDecision(
            child_run_id=child_id,
            parent_run_identity=child.parent_run_identity,
            decision=decision_str,
            reference_set_id=child.reference_set_id,
            reference_set_hash=child.reference_set_hash,
            margins_spec_sha256=child.margins_spec_sha256,
            margins_source=child.margins_source,
            metrics=metrics,
            passed=passed,
            reasons=reasons,
            timestamp=now_iso(),
            who=who,
        )
        # write decision
        (child_dir / "decisions").mkdir(exist_ok=True)
        write_json(child_dir / "decisions" / "promotion.json", pd.to_dict())
        if passed:
            child.status = "promoted"
            write_json(child_dir / "RUN.json", child.to_dict())
            # set active pointer
            reg = Registry(cr)
            reg.set_active(child.parent_run_identity, child_id)
            # audit note
            audit = cr / "audit.jsonl"
            with open(audit, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "promote", "child": child_id, "time": now_iso(), "control_plane": True}) + "\n")
        else:
            child.status = "rejected"
            write_json(child_dir / "RUN.json", child.to_dict())
        return pd
    finally:
        release_lock(cr)


def rollback_child(parent_dir: str | Path, *, child_id: Optional[str] = None,
                   control_root: Optional[str | Path] = None) -> None:
    parent_dir = Path(parent_dir)
    cr = _control_root(parent_dir, control_root)
    acquire_lock(cr)
    try:
        pident = parent_identity(parent_dir)
        reg = Registry(cr)
        reg.set_active(pident, None)
        audit = cr / "audit.jsonl"
        with open(audit, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "rollback", "time": now_iso(), "control_plane": True}) + "\n")
        # mark child rolled_back if exists
        if child_id:
            cd = cr / child_id
            if cd.exists():
                try:
                    c = ChildRun.from_dict(json.loads((cd / "RUN.json").read_text(encoding="utf-8")))
                    c.status = "rolled_back"
                    write_json(cd / "RUN.json", c.to_dict())
                except Exception:
                    pass
    finally:
        release_lock(cr)


def force_unlock_cli(root: str | Path, note: str = "") -> None:
    force_unlock(Path(root), audit_note=note)
