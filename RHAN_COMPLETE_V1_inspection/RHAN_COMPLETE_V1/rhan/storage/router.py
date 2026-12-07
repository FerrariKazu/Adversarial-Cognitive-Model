"""Route artifact categories to different backends/repos (no single repository for everything)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..core.config import BaseConfig
from .base import ArtifactStore, CATEGORIES, UploadPolicy
from .hf import HFStore
from .local import KaggleOutputStore, LocalStore


@dataclass(frozen=True)
class StorageConfig(BaseConfig):
    backend: str = "local"                    # local | kaggle | hf
    local_root: str = "./rhan_artifacts"
    kaggle_root: str = "/kaggle/working/rhan_artifacts"
    kaggle_cap_gib: float = 18.0
    #: category -> HF repo id. Only used when backend == "hf" (local stays the primary working copy).
    hf_repos: tuple = ()                      # tuple of ("category", "owner/repo") pairs
    hf_default_repo: str = ""
    hf_repo_type: str = "model"
    mirror_to_hf: bool = False                # keep local/kaggle as primary and mirror selected categories to HF


class StorageRouter(ArtifactStore):
    """Primary store (local/kaggle) + optional per-category HF mirrors."""

    name = "router"

    def __init__(self, cfg: StorageConfig, policy: Optional[UploadPolicy] = None, hf_api=None):
        self.cfg = cfg
        self.policy = policy or UploadPolicy.default()
        self.primary: ArtifactStore = (KaggleOutputStore(cfg.kaggle_root, cfg.kaggle_cap_gib) if cfg.backend == "kaggle"
                                       else LocalStore(cfg.local_root))
        self.hf_by_category: Dict[str, HFStore] = {}
        if cfg.backend == "hf" or cfg.mirror_to_hf:
            repos = dict(cfg.hf_repos)
            for cat in CATEGORIES:
                repo = repos.get(cat) or cfg.hf_default_repo
                if repo:
                    self.hf_by_category[cat] = self.hf_by_category.get(cat) or HFStore(
                        repo, cfg.hf_repo_type, True, policy=self.policy, api=hf_api)

    def put_file(self, local: Path, key: str, category: str = "checkpoint", datasets: Sequence[str] = ()) -> str:
        if category in self.hf_by_category:
            self.policy.check(category, datasets)      # refuse BEFORE any write so no half-completed state remains
        self.primary.put_file(local, key, category, datasets)
        if category in self.hf_by_category:
            self.hf_by_category[category].put_file(local, key, category, datasets)
        return key

    def get_file(self, key: str, local: Path) -> Path:
        try:
            return self.primary.get_file(key, local)
        except FileNotFoundError:
            for store in self.hf_by_category.values():
                if store.exists(key):
                    return store.get_file(key, local)
            raise

    def exists(self, key: str) -> bool:
        return self.primary.exists(key) or any(s.exists(key) for s in self.hf_by_category.values())

    def list(self, prefix: str = "") -> List[str]:
        out = set(self.primary.list(prefix))
        for s in self.hf_by_category.values():
            out.update(s.list(prefix))
        return sorted(out)
