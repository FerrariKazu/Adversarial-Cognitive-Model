"""Run directories, stage manifests and the execution context handed to every stage runner.

Layout::

    <run_dir>/RUN.json                    run identity (name, seed, config hash, versions) - written once
    <run_dir>/run_config.json             the resolved RunConfig
    <run_dir>/stages/<Sx_name>/           everything one stage produced
        stage_config.json                 the stage's resolved, validated config
        manifest.json                     status, identity, input digests, sha256 of every output, metrics, claims
        log.jsonl                         structured events
        ...                               stage artifacts (checkpoints under ckpt*/)
    <run_dir>/gates/                      gate reports (scope-labelled)
    <run_dir>/export/                     export bundles

A stage manifest carries an *identity* (stage, config hash, seed, data hash, digests of the upstream manifests it consumed).  Resuming
requires the identity to match; a downstream stage whose recorded input digests no longer match the upstream manifests is STALE and is
never reported as complete.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.config import BaseConfig
from ..core.errors import ResumeError, StageBlocked
from ..core.hashing import atomic_write_text, sha256_file, sha256_obj
from ..core.log import JsonlLogger
from ..training.session import SessionManager

STAGE_NAMES: Dict[str, str] = {
    "S0": "S0_features", "S1": "S1_semantic_head", "S2": "S2_object_representation", "S3": "S3_reliability", "S4": "S4_evidence",
    "S5": "S5_world_passive", "S6": "S6_world_action", "S7": "S7_active_perception", "S8": "S8_controller", "S9": "S9_integrated",
}
STAGE_ORDER: Tuple[str, ...] = tuple(STAGE_NAMES)
# Extension stages (V2): adoption experiments and the open-set gate.  They are NOT part of ``run_all`` (the core S0-S9 pipeline is unchanged and its
# identity hashes are unchanged); run them with ``--stages S10`` once their upstream stages are DONE.
EXT_STAGE_NAMES: Dict[str, str] = {"S10": "S10_open_set", "S11": "S11_upsampling", "S12": "S12_looped_world", "S13": "S13_encoder_bench"}
ALL_STAGE_NAMES: Dict[str, str] = {**STAGE_NAMES, **EXT_STAGE_NAMES}
ALL_STAGE_ORDER: Tuple[str, ...] = tuple(ALL_STAGE_NAMES)
MANIFEST_VERSION = 1


class StageStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"          # session budget reached: resume continues from the last checkpoint
    DONE = "DONE"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"        # cannot run: a documented precondition is unmet (reason recorded)
    STALE = "STALE"            # derived only: DONE, but an upstream stage has changed since


def versions() -> Dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = str(torch.version.cuda)
    except Exception:  # noqa: BLE001
        out["torch"] = "unavailable"
    try:
        import rhan
        out["rhan"] = getattr(rhan, "__version__", "0")
    except Exception:  # noqa: BLE001
        pass
    return out


def manifest_digest(m: Dict[str, Any]) -> str:
    """Content identity of a stage result (no timestamps): what downstream stages pin."""
    core = {k: m.get(k) for k in ("stage_id", "status", "config_hash", "data_hash", "seed", "inputs", "outputs", "scope")}
    return sha256_obj(core)[:24]


EVIDENCE_FIELDS = ("status", "invariants", "metrics", "claims", "notes", "blocked_reason")


def evidence_digest(m: Dict[str, Any]) -> str:
    """Digest of the STATEMENTS a manifest makes - measurements, invariants, claims, notes.  ``manifest_digest`` pins a stage's inputs and output files; this pins
    what gates and reports read from the manifest, so a metric that was edited or an invariant that was flipped afterwards is detectable (``verify``) and
    is not used as gate evidence."""
    return sha256_obj(to_jsonable({k: m.get(k) for k in EVIDENCE_FIELDS}))[:24]


class RunLayout:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ---------------------------------------------------------------- paths
    def stage_dir(self, stage_id: str) -> Path:
        return self.root / "stages" / ALL_STAGE_NAMES[stage_id]

    def manifest_path(self, stage_id: str) -> Path:
        return self.stage_dir(stage_id) / "manifest.json"

    @property
    def gates_dir(self) -> Path:
        return self.root / "gates"

    @property
    def export_dir(self) -> Path:
        return self.root / "export"

    @property
    def run_json(self) -> Path:
        return self.root / "RUN.json"

    # ---------------------------------------------------------------- manifests
    def load_manifest(self, stage_id: str) -> Optional[Dict[str, Any]]:
        p = self.manifest_path(stage_id)
        return json.loads(p.read_text()) if p.exists() else None

    def write_manifest(self, stage_id: str, m: Dict[str, Any]) -> None:
        m = dict(m)
        m["digest"] = manifest_digest(m)
        m["evidence_digest"] = evidence_digest(m)
        m["manifest_version"] = MANIFEST_VERSION
        atomic_write_text(self.manifest_path(stage_id), json.dumps(to_jsonable(m), indent=2, sort_keys=True, allow_nan=False))

    def evidence_intact(self, stage_id: str) -> bool:
        """True iff the manifest's measurements/invariants/claims are exactly what was written (see ``evidence_digest``).  A missing manifest is not intact."""
        m = self.load_manifest(stage_id)
        return m is not None and m.get("evidence_digest") == evidence_digest(m)

    def digest_of(self, stage_id: str) -> Optional[str]:
        m = self.load_manifest(stage_id)
        return None if m is None else m.get("digest")

    def status(self, stage_id: str) -> StageStatus:
        """Effective status: a DONE stage whose upstream digests changed is STALE."""
        m = self.load_manifest(stage_id)
        if m is None:
            return StageStatus.PENDING
        st = StageStatus(m["status"])
        if st == StageStatus.DONE:
            for up, dg in (m.get("inputs") or {}).items():
                if self.digest_of(up) != dg:
                    return StageStatus.STALE
        return st

    def summary(self) -> Dict[str, str]:
        return {s: self.status(s).value for s in STAGE_ORDER}

    # ---------------------------------------------------------------- run identity
    def write_run(self, run_cfg_dict: Dict[str, Any], config_hash: str, seed: int, name: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ident = {"name": name, "seed": seed, "config_hash": config_hash}
        if self.run_json.exists():
            old = json.loads(self.run_json.read_text())
            if old.get("seed") != seed or old.get("config_hash") != config_hash:
                raise ResumeError(f"{self.run_json} belongs to a different experiment (seed/config differ); use a new --run-dir (or restore the original configuration)")
            return
        atomic_write_text(self.run_json, json.dumps({**ident, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                     "versions": versions()}, indent=2, sort_keys=True))
        atomic_write_text(self.root / "run_config.json", json.dumps(run_cfg_dict, indent=2, sort_keys=True, default=_json_default))

    def read_run(self) -> Optional[Dict[str, Any]]:
        return json.loads(self.run_json.read_text()) if self.run_json.exists() else None


def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _strict(o: Any) -> Any:
    """Replace non-finite floats (not valid strict JSON) by None / "Infinity" / "-Infinity" so every written file parses in any JSON reader."""
    if isinstance(o, float):
        if o != o:
            return None
        if o in (float("inf"), float("-inf")):
            return "Infinity" if o > 0 else "-Infinity"
        return o
    if isinstance(o, dict):
        return {k: _strict(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_strict(v) for v in o]
    return o


def to_jsonable(obj: Any) -> Any:
    return _strict(json.loads(json.dumps(obj, default=_json_default, allow_nan=True)))


@dataclass
class StageOutcome:
    status: StageStatus = StageStatus.DONE
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    claims: List[str] = field(default_factory=list)         # scoped statements this stage supports (never "validated" without a gate)
    invariants: Dict[str, bool] = field(default_factory=dict)
    blocked_reason: str = ""
    data_hash: str = ""                                    # S0 only: identity of the data every later stage inherits


@dataclass
class StageContext:
    layout: RunLayout
    stage_id: str
    cfg: BaseConfig
    data_cfg: BaseConfig
    seed: int
    scope: str
    logger: JsonlLogger
    session: Optional[SessionManager] = None
    store: Any = None                                       # optional ArtifactStore for checkpoint mirroring
    run_name: str = "rhan-run"

    @property
    def dir(self) -> Path:
        d = self.layout.stage_dir(self.stage_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def upstream_dir(self, stage_id: str) -> Path:
        st = self.layout.status(stage_id)
        if st != StageStatus.DONE:
            raise StageBlocked(f"{self.stage_id} needs {stage_id} to be DONE, but it is {st.value}")
        return self.layout.stage_dir(stage_id)

    def write_json(self, rel: str, obj: Any) -> str:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, json.dumps(to_jsonable(obj), indent=2, sort_keys=True, allow_nan=False))
        return rel

    def read_json(self, stage_id: str, rel: str) -> Any:
        return json.loads((self.upstream_dir(stage_id) / rel).read_text())

    def save_npy(self, rel: str, arr: np.ndarray) -> str:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, np.asarray(arr))
        tmp.replace(p)
        return rel

    def load_npy(self, stage_id: str, rel: str) -> np.ndarray:
        return np.load(self.upstream_dir(stage_id) / rel)


def hash_outputs(stage_dir: Path, exclude: Sequence[str] = ("manifest.json", "log.jsonl")) -> Dict[str, str]:
    """sha256 of every regular file under the stage directory except the manifest/log themselves and rolling checkpoints' temp files."""
    out: Dict[str, str] = {}
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file() or p.name in exclude or p.suffix == ".tmp" or ".tmp." in p.name:
            continue
        rel = p.relative_to(stage_dir).as_posix()
        if rel.startswith(("ckpt", "_work")) or "/ckpt" in rel or "/_work" in rel:
            continue                     # checkpoints are resumable state, hashed by their own sidecars, not part of the result identity
        out[rel] = sha256_file(p)
    return out


def verify_outputs(stage_dir: Path, outputs: Dict[str, str]) -> List[str]:
    problems: List[str] = []
    for rel, h in outputs.items():
        p = stage_dir / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256_file(p) != h:
            problems.append(f"hash mismatch: {rel}")
    return problems
