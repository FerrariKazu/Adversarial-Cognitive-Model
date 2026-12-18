from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Optional, Sequence

from ..core.hashing import sha256_file
from .base import ArtifactStore, StorageCapExceeded, StorageError, UploadPolicy


class LocalStore(ArtifactStore):
    """Directory-backed store. ``put_file`` copies atomically (temp + rename) and verifies the hash."""

    name = "local"

    def __init__(self, root: str | Path, policy: Optional[UploadPolicy] = None, cap_bytes: Optional[int] = None,
                 enforce_policy: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.policy = policy or UploadPolicy.default()
        self.cap_bytes = cap_bytes
        self.enforce_policy = enforce_policy   # local copies stay on the machine; policy matters for remote backends

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise StorageError(f"key escapes store root: {key}")
        return p

    def usage_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def put_file(self, local: Path, key: str, category: str = "checkpoint", datasets: Sequence[str] = ()) -> str:
        if self.enforce_policy:
            self.policy.check(category, datasets)
        local = Path(local)
        dst = self._p(key)
        size = local.stat().st_size
        if self.cap_bytes is not None:
            old = dst.stat().st_size if dst.exists() else 0
            if self.usage_bytes() - old + size > self.cap_bytes:
                raise StorageCapExceeded(f"{self.name}: writing {key} ({size} B) would exceed the cap of {self.cap_bytes} B")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
        shutil.copyfile(local, tmp)
        if sha256_file(tmp) != sha256_file(local):
            tmp.unlink(missing_ok=True)
            raise StorageError(f"copy verification failed for {key}")
        os.replace(tmp, dst)
        return key

    def get_file(self, key: str, local: Path) -> Path:
        src = self._p(key)
        if not src.exists():
            raise FileNotFoundError(key)
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local)
        return local

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def list(self, prefix: str = "") -> List[str]:
        base = self.root
        out = [str(f.relative_to(base)) for f in base.rglob("*") if f.is_file() and not f.name.startswith(".")]
        return sorted(k for k in out if k.startswith(prefix))


class KaggleOutputStore(LocalStore):
    """``/kaggle/working`` store with a hard cap (default 18 GiB of the ~20 GiB limit, leaving headroom)."""

    name = "kaggle_output"

    def __init__(self, root: str | Path = "/kaggle/working/rhan_artifacts", cap_gib: float = 18.0, **kw):
        super().__init__(root, cap_bytes=int(cap_gib * (1 << 30)), **kw)
