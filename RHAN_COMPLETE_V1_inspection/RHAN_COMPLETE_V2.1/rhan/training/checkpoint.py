"""Atomic, verifiable, identity-checked checkpoints.

Layout under ``<run_dir>/ckpt``:
    rolling_<step>.pt (+ .sha256)   last ``keep`` periodic checkpoints
    best.pt            (+ .sha256)  best validation checkpoint
    LATEST.json                     {"file","step","sha256"} pointer, written last (commit point)
    RUN_IDENTITY.json               what experiment this directory belongs to

A resumed job must continue the SAME experiment: ``identity`` (stage id, config hash, data-manifest hash,
seed, world size) is compared on load; a mismatch raises ``ResumeError`` instead of silently starting a
different run.  Corrupt latest checkpoints are skipped in favour of the previous valid one.

Security note: checkpoints are loaded with ``torch.load(weights_only=False)`` because they carry RNG
and sampler state.  They are only ever loaded after their SHA-256 matched the sidecar written by this
class; never load checkpoints from untrusted sources with this class.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..core.errors import IntegrityError, ResumeError
from ..core.hashing import atomic_write_text, sha256_file

IDENTITY_KEYS = ("stage_id", "config_hash", "data_hash", "seed", "world")


class CheckpointManager:
    def __init__(self, run_dir: str | Path, keep: int = 3):
        self.dir = Path(run_dir) / "ckpt"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep

    # ------------------------------------------------------------------ identity
    def write_identity(self, identity: Dict[str, Any]) -> None:
        p = self.dir / "RUN_IDENTITY.json"
        if p.exists():
            self.check_identity(identity)
            return
        atomic_write_text(p, json.dumps({k: identity.get(k) for k in IDENTITY_KEYS}, sort_keys=True))

    def check_identity(self, identity: Dict[str, Any]) -> None:
        p = self.dir / "RUN_IDENTITY.json"
        if not p.exists():
            return
        have = json.loads(p.read_text(encoding="utf-8"))
        diff = {k: (have.get(k), identity.get(k)) for k in IDENTITY_KEYS if have.get(k) != identity.get(k)}
        if diff:
            raise ResumeError(f"this directory belongs to a different experiment; mismatch (stored, requested): {diff}")

    # ------------------------------------------------------------------ save
    def _save_file(self, state: Dict[str, Any], path: Path) -> str:
        tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        digest = sha256_file(tmp)
        os.replace(tmp, path)
        atomic_write_text(path.with_name(path.name + ".sha256"), digest)
        return digest

    def save_rolling(self, state: Dict[str, Any], step: int) -> Path:
        path = self.dir / f"rolling_{step:09d}.pt"
        digest = self._save_file(state, path)
        atomic_write_text(self.dir / "LATEST.json", json.dumps({"file": path.name, "step": step, "sha256": digest}))
        self._prune()
        return path

    def save_best(self, state: Dict[str, Any], step: int, metric: float) -> Path:
        path = self.dir / "best.pt"
        digest = self._save_file(state, path)
        atomic_write_text(self.dir / "BEST.json", json.dumps({"step": step, "metric": metric, "sha256": digest}))
        return path

    def _prune(self) -> None:
        files = sorted(self.rolling_files())
        for f in files[:-self.keep]:
            f.unlink(missing_ok=True)
            f.with_name(f.name + ".sha256").unlink(missing_ok=True)

    def rolling_files(self) -> List[Path]:
        return sorted(p for p in self.dir.glob("rolling_*.pt"))

    # ------------------------------------------------------------------ load
    def verify_file(self, path: Path) -> bool:
        side = path.with_name(path.name + ".sha256")
        if not path.exists() or not side.exists():
            return False
        return sha256_file(path) == side.read_text(encoding="utf-8").strip()

    def load_latest(self, identity: Optional[Dict[str, Any]] = None, map_location="cpu") -> Optional[Dict[str, Any]]:
        if identity is not None:
            self.check_identity(identity)
        candidates = list(reversed(self.rolling_files()))
        for p in candidates:
            if self.verify_file(p):
                return torch.load(p, map_location=map_location, weights_only=False)
        if candidates:
            raise IntegrityError(f"all rolling checkpoints in {self.dir} failed SHA-256 verification")
        return None

    def load_best(self, map_location="cpu") -> Optional[Dict[str, Any]]:
        p = self.dir / "best.pt"
        if not p.exists():
            return None
        if not self.verify_file(p):
            raise IntegrityError("best.pt failed SHA-256 verification")
        return torch.load(p, map_location=map_location, weights_only=False)

    def best_info(self) -> Optional[Dict[str, Any]]:
        p = self.dir / "BEST.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # ------------------------------------------------------------------ manifest
    def manifest(self) -> Dict[str, Any]:
        files = {}
        for p in sorted(self.dir.glob("*.pt")):
            files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        return {"dir": str(self.dir), "files": files, "latest": self._read("LATEST.json"), "best": self._read("BEST.json"),
                "identity": self._read("RUN_IDENTITY.json")}

    def _read(self, name: str):
        p = self.dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def upload_all(self, store, key_prefix: str, category: str = "checkpoint", datasets=()) -> List[str]:
        """Push rolling/best checkpoints + pointers to an ArtifactStore (HF/local), pointers LAST."""
        keys = []
        for p in sorted(self.dir.glob("*.pt")) + sorted(self.dir.glob("*.pt.sha256")):
            keys.append(store.put_file(p, f"{key_prefix}/{p.name}", category, datasets))
        for n in ("RUN_IDENTITY.json", "BEST.json", "LATEST.json"):
            if (self.dir / n).exists():
                keys.append(store.put_file(self.dir / n, f"{key_prefix}/{n}", category, datasets))
        return keys

    def download_all(self, store, key_prefix: str) -> int:
        n = 0
        for key in store.list(key_prefix):
            name = key.split("/")[-1]
            store.get_file(key, self.dir / name)
            n += 1
        return n
