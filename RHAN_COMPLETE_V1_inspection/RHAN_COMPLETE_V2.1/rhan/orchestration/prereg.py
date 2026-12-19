"""Pre-registration of gate thresholds (D-037): freeze a threshold file into a run directory BEFORE the run's S1 starts, and refuse to change it afterwards.

``freeze`` copies the file to ``<run>/prereg/frozen_specs.json`` and writes ``<run>/prereg/FROZEN.json`` (sha256, UTC time, who).  A second freeze with the same file is a
no-op; with a different file it is refused.  ``verify`` re-hashes.  ``validate --specs <run>/prereg/frozen_specs.json`` then grades every gate against exactly those thresholds.
Underscore keys (``_status``, ``_principle``) and per-gate ``rationale`` strings are documentation; only ``thresholds``, ``min_clusters`` and ``derivation`` are read by the gate code."""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..core.errors import ConfigError
from ..core.hashing import atomic_write_text, sha256_bytes
from ..evaluation.collectors import load_specs
from .context import RunLayout, StageStatus


def _clean(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {k: {kk: vv for kk, vv in v.items() if kk in ("thresholds", "min_clusters", "derivation")} for k, v in raw.items() if not k.startswith("_")}


def freeze(run_dir: str | Path, spec_file: str | Path, who: str = "operator", allow_after_start: bool = False, also: Sequence[str | Path] = ()) -> Dict[str, Any]:
    layout = RunLayout(run_dir)
    pre = layout.root / "prereg"
    src = Path(spec_file)
    raw_bytes = src.read_bytes()
    extras = {Path(a).name: sha256_bytes(Path(a).read_bytes()) for a in also}      # other pre-registered files (e.g. the G8 margins) frozen with the thresholds
    digest = sha256_bytes(raw_bytes + b"".join(f"|{k}:{v}".encode() for k, v in sorted(extras.items())))
    started = [s for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9") if layout.status(s) != StageStatus.PENDING]
    mark = pre / "FROZEN.json"
    if mark.exists():
        prev = json.loads(mark.read_text(encoding="utf-8"))
        if prev["sha256"] != digest:
            raise ConfigError(f"this run's thresholds were frozen on {prev['frozen_at']} with sha256 {prev['sha256'][:16]}…; a different file ({digest[:16]}…) is refused. "
                              "Start a new run directory to pre-register different thresholds.")
        return prev
    if started and not allow_after_start:
        raise ConfigError(f"stage(s) {started} have already started in this run: thresholds frozen now would not be pre-registered. Freeze before S1, or pass --allow-after-start "
                          "(the record then says so and the thresholds count as dev-derived at best).")
    raw = json.loads(raw_bytes)
    cleaned = _clean(raw)
    tmp = pre / "_check.json"
    pre.mkdir(parents=True, exist_ok=True)
    atomic_write_text(tmp, json.dumps(cleaned, sort_keys=True))
    try:
        specs = load_specs(tmp)                                           # validates metric names, numbers, min_clusters and the derivation prefix
    finally:
        tmp.unlink(missing_ok=True)
    frozen = [g for g, s in specs.items() if s.is_frozen]
    atomic_write_text(pre / "frozen_specs.json", json.dumps(cleaned, indent=2, sort_keys=True))
    for a in also:
        atomic_write_text(pre / Path(a).name, Path(a).read_text(encoding="utf-8"))
    rec = {"sha256": digest, "source": str(src.name), "frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "who": who,
           "gates_frozen": frozen, "also_frozen": extras, "stages_already_started": started, "pre_registered": not started,
           "note": "record this sha256 outside the run directory (a file kept next to its data detects corruption, not deliberate replacement)"}
    atomic_write_text(mark, json.dumps(rec, indent=2, sort_keys=True))
    return rec


def verify(run_dir: str | Path) -> Dict[str, Any]:
    layout = RunLayout(run_dir)
    pre = layout.root / "prereg"
    mark = pre / "FROZEN.json"
    if not mark.exists():
        raise ConfigError("nothing frozen in this run directory")
    rec = json.loads(mark.read_text(encoding="utf-8"))
    cleaned = (pre / "frozen_specs.json").read_bytes()
    ok = sha256_bytes(cleaned) == sha256_bytes(json.dumps(json.loads(cleaned), indent=2, sort_keys=True).encode()) and bool(rec["sha256"])
    return {"ok": ok, **rec}


def freeze_addendum(run_dir: str | Path, spec_file: str | Path, name: str, stages: Sequence[str], who: str = "operator") -> Dict[str, Any]:
    """Pre-register thresholds for gates added AFTER a run's main freeze (V2 extension gates such as G11), as long as the stages that produce their metrics have not run.

    The original ``frozen_specs.json`` and ``FROZEN.json`` are not touched.  A combined file ``frozen_specs_with_<name>.json`` (original gates + addendum gates) is written
    for ``validate --specs``, together with ``ADDENDUM_<name>.json`` (sha256 of the addendum, time, the stages that must not have started).  Refused when one of ``stages``
    has already started (the thresholds would not be pre-registered), when the main freeze is missing, or when the addendum was already frozen with a different file."""
    layout = RunLayout(run_dir)
    pre = layout.root / "prereg"
    if not (pre / "FROZEN.json").exists():
        raise ConfigError("freeze the main thresholds first (scripts/freeze_thresholds.py)")
    started = [s_ for s_ in stages if layout.status(s_) != StageStatus.PENDING]
    raw_bytes = Path(spec_file).read_bytes()
    digest = sha256_bytes(raw_bytes)
    mark = pre / f"ADDENDUM_{name}.json"
    if mark.exists():
        prev = json.loads(mark.read_text(encoding="utf-8"))
        if prev["sha256"] != digest:
            raise ConfigError(f"addendum {name!r} was frozen on {prev['frozen_at']} with a different file; refused")
        return prev
    if started:
        raise ConfigError(f"stage(s) {started} have already run in this run: addendum thresholds frozen now would not be pre-registered. Use a new run directory.")
    base = json.loads((pre / "frozen_specs.json").read_text(encoding="utf-8"))
    add = _clean(json.loads(raw_bytes))
    clash = sorted(set(base) & set(add))
    if clash:
        raise ConfigError(f"addendum redefines already frozen gate(s) {clash}")
    merged = {**base, **add}
    tmp = pre / "_check.json"
    atomic_write_text(tmp, json.dumps(merged, sort_keys=True))
    try:
        specs = load_specs(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    atomic_write_text(pre / f"frozen_specs_with_{name}.json", json.dumps(merged, indent=2, sort_keys=True))
    rec = {"sha256": digest, "source": Path(spec_file).name, "frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "who": who,
           "gates_frozen": sorted(g for g in add if specs[g].is_frozen), "stages_required_pending": list(stages), "pre_registered": True,
           "note": "the original freeze is unchanged; validate with --specs <run>/prereg/frozen_specs_with_" + name + ".json"}
    atomic_write_text(mark, json.dumps(rec, indent=2, sort_keys=True))
    return rec
