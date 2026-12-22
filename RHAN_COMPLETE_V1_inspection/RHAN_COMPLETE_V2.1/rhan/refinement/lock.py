from __future__ import annotations

import json
import os
import platform
import socket
import time
from pathlib import Path
from typing import Optional

from .control import now_iso, host_name


class LockBusy(Exception):
    pass


def _lock_path(root: Path) -> Path:
    return Path(root) / "LOCK"


def acquire_lock(root: Path, force: bool = False) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lp = _lock_path(root)
    payload = {"pid": os.getpid(), "host": host_name(), "time": now_iso()}
    # O_EXCL
    try:
        fd = os.open(str(lp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        if force:
            # record audit note before removing handled by caller; here just remove
            try:
                lp.unlink()
            except OSError:
                pass
            fd = os.open(str(lp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        else:
            raise LockBusy(f"lock exists at {lp}")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    return lp


def release_lock(root: Path) -> None:
    lp = _lock_path(Path(root))
    try:
        lp.unlink()
    except FileNotFoundError:
        pass


def force_unlock(root: Path, audit_note: str = "") -> None:
    root = Path(root)
    lp = _lock_path(root)
    # record audit note
    audit = root / "audit.jsonl"
    try:
        with open(audit, "a", encoding="utf-8") as f:
            import json as _j
            f.write(_j.dumps({"event": "unlock", "force": True, "note": audit_note, "time": now_iso()}) + "\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass
    try:
        lp.unlink()
    except FileNotFoundError:
        pass


def is_locked(root: Path) -> bool:
    return _lock_path(Path(root)).exists()


def read_lock(root: Path) -> Optional[dict]:
    lp = _lock_path(Path(root))
    if not lp.exists():
        return None
    try:
        return json.loads(lp.read_text(encoding="utf-8"))
    except Exception:
        return None
