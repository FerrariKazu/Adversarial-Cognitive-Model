"""Per-episode checkpoint for the S8 controller comparison (D-301): a restarted run does not redo finished episodes.

A language-model G8 run is hours long and Colab sessions end (5 h limit, quota, a restart).  After each episode the results of every policy, the
challenger's controller decisions/inputs (for the harness consistency checks) and the length of the hash-chained audit log are written to
``_work/episode_cache/``.  A restart reloads the longest valid prefix of episodes, truncates the audit log to the length recorded with the last of them
(a hash chain is prefix-consistent, so the truncated file still verifies) and continues.

The cache is bound to an identity (config hash, model label and fingerprint, seed, the episode keys, and the digests of every upstream stage): any
difference discards it.  It lives in ``_work/`` (excluded from the stage digest); files are written atomically.  The files are Python pickles written
and read only by this code on the same machine/run directory: do not load a cache from an untrusted source.  The final numbers are computed from the
same EpisodeResult objects either way, so a resumed run and an uninterrupted run give the same result for a deterministic model."""
from __future__ import annotations

import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.hashing import sha256_obj

_HEADER = "header.json"


class EpisodeCache:
    def __init__(self, root: Path, identity: Dict[str, Any], keys: List[str]):
        self.root = Path(root)
        self.header = {"format": "rhan-s8-episode-cache/1", "identity": sha256_obj(identity), "keys": sha256_obj(list(keys)), "n_episodes": len(keys)}
        self.keys = list(keys)
        self._loaded: Dict[int, Dict[str, Any]] = {}
        self.resumed = 0

    # ------------------------------------------------------------------------------------------------ start
    def prepare(self, audit_path: Path) -> int:
        """Validate/reset the cache and the audit log; return the number of episodes that will be reloaded (a prefix 0..n-1)."""
        hp = self.root / _HEADER
        ok = False
        try:
            ok = hp.exists() and json.loads(hp.read_text(encoding="utf-8")) == self.header
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            shutil.rmtree(self.root, ignore_errors=True)
            self.root.mkdir(parents=True, exist_ok=True)
            self._atomic(hp, json.dumps(self.header, sort_keys=True).encode())
            Path(audit_path).unlink(missing_ok=True)
            return 0
        n, last_len = 0, 0
        while n < len(self.keys):
            rec = self._read(n)
            if rec is None or rec.get("key") != self.keys[n]:
                break
            self._loaded[n] = rec
            last_len = int(rec["log_len"])
            n += 1
        for j in range(n, len(self.keys)):                       # anything after the valid prefix is dropped
            (self.root / f"ep_{j:05d}.pkl").unlink(missing_ok=True)
        self._truncate_audit(Path(audit_path), last_len if n else 0)
        self.resumed = n
        return n

    def _truncate_audit(self, path: Path, n_lines: int) -> None:
        if not path.exists():
            if n_lines:                                          # the cache says decisions were logged but the log is gone: unusable
                self._loaded.clear()
                self.resumed = 0
                shutil.rmtree(self.root, ignore_errors=True)
                self.root.mkdir(parents=True, exist_ok=True)
                self._atomic(self.root / _HEADER, json.dumps(self.header, sort_keys=True).encode())
            return
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < n_lines:                                 # log shorter than the checkpoint says: discard everything and start over
            self._loaded.clear()
            self.resumed = 0
            shutil.rmtree(self.root, ignore_errors=True)
            self.root.mkdir(parents=True, exist_ok=True)
            self._atomic(self.root / _HEADER, json.dumps(self.header, sort_keys=True).encode())
            path.unlink(missing_ok=True)
            return
        self._atomic(path, ("\n".join(lines[:n_lines]) + ("\n" if n_lines else "")).encode())

    # ------------------------------------------------------------------------------------------------ use
    def get(self, i: int, key: str) -> Optional[Dict[str, Any]]:
        rec = self._loaded.get(i)
        return rec if rec is not None and rec.get("key") == key else None

    def put(self, i: int, key: str, results: Dict[str, Any], kinds: Dict[str, Any], log_len: int) -> None:
        self._atomic(self.root / f"ep_{i:05d}.pkl", pickle.dumps({"key": key, "results": results, "kinds": kinds, "log_len": int(log_len)}, protocol=4))

    # ------------------------------------------------------------------------------------------------ io
    def _read(self, i: int) -> Optional[Dict[str, Any]]:
        p = self.root / f"ep_{i:05d}.pkl"
        if not p.exists():
            return None
        try:
            return pickle.loads(p.read_bytes())
        except Exception:  # noqa: BLE001  (a truncated/corrupt file simply ends the valid prefix)
            return None

    @staticmethod
    def _atomic(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
