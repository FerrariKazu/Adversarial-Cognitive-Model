from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..core.hashing import atomic_write_text, sha256_file, sha256_obj


def control_root_for(parent: str | Path, override: Optional[str | Path] = None) -> Path:
    p = Path(parent)
    if override is not None:
        return Path(override)
    return Path(str(p) + ".refinements")


def tree_digest(root: Path) -> str:
    import os as _os
    h = hashlib.sha256()
    if not root.exists():
        return h.hexdigest()
    for dirpath, dirnames, filenames in _os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            pp = Path(dirpath) / name
            try:
                h.update(str(pp.relative_to(root)).encode() + b"\0" + pp.read_bytes() + b"\1")
            except OSError:
                pass
        for name in dirnames:
            h.update(b"d:" + str((Path(dirpath) / name).relative_to(root)).encode() + b"\0")
    return h.hexdigest()


def parent_identity(parent_dir: str | Path) -> str:
    from ..orchestration.context import RunLayout
    rl = RunLayout(parent_dir)
    run = rl.read_run() or {}
    cfg_hash = run.get("config_hash")
    # identity hash of parent run: use config_hash or run name; fall back to tree digest
    if cfg_hash:
        return str(cfg_hash)
    # try run_config
    rc = Path(parent_dir) / "run_config.json"
    if rc.exists():
        try:
            import json as _j
            d = _j.loads(rc.read_text(encoding="utf-8"))
            return sha256_obj(d)[:16]
        except Exception:
            pass
    return tree_digest(Path(parent_dir))


def read_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


def write_atomic(path: str | Path, text: str) -> None:
    atomic_write_text(path, text)


def ensure_control_root(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "batches").mkdir(exist_ok=True) if False else None
    return root


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def host_name() -> str:
    return platform.node() or "localhost"
