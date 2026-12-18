"""Optional private Hugging Face repository backend (rate-limit aware).

``HF_TOKEN`` is read from the environment.  Several repositories may be used: see ``StorageRouter``.
Learned from the Stage 0A sync code: HTTP 429 responses carry ``Retry-After``; commits are batched
(``create_commit`` with many operations) rather than one commit per file.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from .base import ArtifactStore, StorageError, UploadPolicy, UploadRefused


class HFStore(ArtifactStore):
    name = "hf"

    def __init__(self, repo_id: str, repo_type: str = "model", private: bool = True, token: Optional[str] = None,
                 policy: Optional[UploadPolicy] = None, api: Any = None, max_retries: int = 6,
                 sleep: Callable[[float], None] = time.sleep, revision: str = "main"):
        self.repo_id, self.repo_type, self.private = repo_id, repo_type, private
        self.token = token or os.environ.get("HF_TOKEN")
        self.policy = policy or UploadPolicy.default()
        self.max_retries, self._sleep, self.revision = max_retries, sleep, revision
        if api is not None:
            self.api = api
        else:
            from huggingface_hub import HfApi
            self.api = HfApi(token=self.token)
        self._created = False

    def _ensure_repo(self):
        if not self._created:
            self._with_retry(lambda: self.api.create_repo(self.repo_id, repo_type=self.repo_type, private=self.private,
                                                          exist_ok=True))
            self._created = True

    def _with_retry(self, fn):
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as ex:  # noqa: BLE001  (hub raises several exception classes)
                msg = str(ex)
                transient = ("429" in msg) or ("rate limit" in msg.lower()) or ("timed out" in msg.lower()) \
                    or ("503" in msg) or ("502" in msg) or ("Connection" in msg)
                if not transient or attempt == self.max_retries - 1:
                    raise StorageError(f"HF operation failed after {attempt + 1} attempt(s): {msg[:300]}") from ex
                m = re.search(r"[Rr]etry-[Aa]fter[\"':\s]+(\d+)", msg)
                self._sleep(float(m.group(1)) if m else delay)
                delay = min(delay * 2, 120.0)
        raise StorageError("unreachable")

    def put_file(self, local: Path, key: str, category: str = "checkpoint", datasets: Sequence[str] = ()) -> str:
        self.policy.check(category, datasets)
        if not self.token:
            raise UploadRefused("HF_TOKEN is not set")
        self._ensure_repo()
        self._with_retry(lambda: self.api.upload_file(path_or_fileobj=str(local), path_in_repo=key, repo_id=self.repo_id,
                                                      repo_type=self.repo_type))
        return key

    def put_many(self, items: Sequence[tuple], category: str = "checkpoint", datasets: Sequence[str] = (),
                 message: str = "rhan artifacts") -> List[str]:
        """Batch several (local_path, key) pairs into ONE commit."""
        self.policy.check(category, datasets)
        self._ensure_repo()
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p)) for p, k in items]
        self._with_retry(lambda: self.api.create_commit(repo_id=self.repo_id, repo_type=self.repo_type, operations=ops,
                                                        commit_message=message))
        return [k for _, k in items]

    def get_file(self, key: str, local: Path) -> Path:
        from huggingface_hub import hf_hub_download
        p = self._with_retry(lambda: hf_hub_download(self.repo_id, key, repo_type=self.repo_type, token=self.token,
                                                     revision=self.revision))
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(Path(p).read_bytes())
        return local

    def exists(self, key: str) -> bool:
        return key in self.list()

    def list(self, prefix: str = "") -> List[str]:
        try:
            files = self._with_retry(lambda: self.api.list_repo_files(self.repo_id, repo_type=self.repo_type))
        except StorageError:
            return []
        return sorted(f for f in files if f.startswith(prefix))
