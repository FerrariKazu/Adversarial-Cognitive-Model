"""Getting finished artifacts off a Kaggle notebook: secrets, a private Hugging Face repository, and the upload of an export bundle.

What leaves the notebook is decided by ``rhan export`` (which withholds anything the data-rights policy does not allow) and checked AGAIN here, per file, by
``UploadPolicy`` inside the store: two independent refusals must both be wrong for a derived artifact of an unreviewed dataset to be uploaded.  Raw dataset
images are refused unconditionally by both.  Nothing here uploads anything by itself: ``publish_bundle`` is called by a person (notebook 11 shows how) and
``dry_run=True`` lists what it would do.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.errors import ConfigError, DependencyUnavailable, IntegrityError
from ..core.hashing import sha256_file
from ..storage.base import ArtifactStore, UploadPolicy, UploadRefused

SECRET_ENV_PREFIX = ""                                  # secrets are looked up under their own name first, then via Kaggle's secrets client


def get_secret(name: str, environ: Optional[Mapping[str, str]] = None, *, try_kaggle: bool = True) -> Optional[str]:
    """The value of a secret, or None.  Order: the environment, then (when ``try_kaggle``) the Kaggle notebook's secrets client.  The value is returned to the
    caller and is never logged, printed or written by this package."""
    env = os.environ if environ is None else environ
    v = env.get(name)
    if v:
        return v
    if try_kaggle:
        try:
            from kaggle_secrets import UserSecretsClient                                   # only importable inside a Kaggle notebook
            v = UserSecretsClient().get_secret(name)
            return v or None
        except Exception:  # noqa: BLE001  not on Kaggle, secret not attached, or the client failed: "no secret" in every case
            return None
    return None


def make_hf_store(repo_id: str, *, token: Optional[str] = None, environ: Optional[Mapping[str, str]] = None, policy: Optional[UploadPolicy] = None,
                  api: Any = None, repo_type: str = "model", private: bool = True, try_kaggle: bool = True) -> ArtifactStore:
    """A private Hugging Face repository as an ``ArtifactStore``.  ``api`` is for tests (a stand-in with the ``HfApi`` methods the store uses)."""
    from ..storage.hf import HFStore
    if not repo_id or "/" not in repo_id:
        raise ConfigError(f"hf repo id must look like 'owner/name' (got {repo_id!r})")
    tok = token or get_secret("HF_TOKEN", environ, try_kaggle=try_kaggle)
    if api is None and not tok:
        raise ConfigError("no Hugging Face token: add a Kaggle secret named HF_TOKEN (Add-ons > Secrets) and attach it to this notebook, or set $HF_TOKEN")
    if api is None:
        import importlib.util
        if importlib.util.find_spec("huggingface_hub") is None:
            raise DependencyUnavailable("huggingface_hub is not installed: `pip install huggingface_hub`")
    return HFStore(repo_id, repo_type, private, token=tok, policy=policy, api=api)


@dataclass
class PublishReport:
    uploaded: List[str] = field(default_factory=list)
    refused: Dict[str, str] = field(default_factory=dict)
    bytes_uploaded: int = 0
    dry_run: bool = False
    manifest_sha256: str = ""

    @property
    def complete(self) -> bool:
        return not self.refused

    def to_dict(self) -> Dict[str, Any]:
        return {"uploaded": self.uploaded, "refused": self.refused, "bytes_uploaded": self.bytes_uploaded, "dry_run": self.dry_run,
                "manifest_sha256": self.manifest_sha256, "complete": self.complete}


def publish_bundle(bundle_dir: str | Path, store: ArtifactStore, *, prefix: str = "", datasets: Optional[Sequence[str]] = None, dry_run: bool = False,
                   expect_manifest_sha256: Optional[str] = None) -> PublishReport:
    """Upload an export bundle (``rhan export`` output) to ``store``, file by file, each under its artifact category.

    1. the bundle is verified against its own ``MANIFEST.sha256`` first (a damaged or edited bundle is not uploaded); pass ``expect_manifest_sha256`` (printed
       by ``export``) to also anchor the manifest itself;
    2. every file goes through the store's ``UploadPolicy`` for the bundle's datasets: a refusal is recorded against that file and the others continue, so
       one withheld category does not hide what was uploaded;
    3. ``EXPORT.json`` and ``MANIFEST.sha256`` go last: a bundle that is only partly uploaded has no manifest in the store, so it cannot be mistaken for complete.
    """
    from ..orchestration.export import EXPORT_NAME, MANIFEST_NAME, classify, verify_bundle
    b = Path(bundle_dir)
    rep = verify_bundle(b, expect_manifest_sha256=expect_manifest_sha256)
    if not rep.get("ok"):
        raise IntegrityError(f"{b} does not verify against its manifest; not uploading: {rep.get('issues', [])[:5]}")
    try:
        meta = json.loads((b / EXPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise IntegrityError(f"{b / EXPORT_NAME} is unreadable: {e}") from e
    ds = tuple(datasets) if datasets is not None else (str(meta.get("dataset_id") or "unknown"),)
    pre = prefix.strip("/") + "/" if prefix.strip("/") else ""
    policy = getattr(store, "policy", None) or UploadPolicy.default()
    out = PublishReport(dry_run=dry_run, manifest_sha256=sha256_file(b / MANIFEST_NAME))
    files = sorted(p for p in (b / "files").rglob("*") if p.is_file()) if (b / "files").is_dir() else []
    for p in files:
        rel = p.relative_to(b / "files").as_posix()
        cat, _ = classify(rel)
        key = pre + rel
        try:
            if dry_run:
                policy.check(cat, ds)                                                       # a dry run answers with the policy's real verdict
            else:
                store.put_file(p, key, cat, ds)
            out.uploaded.append(key)
            out.bytes_uploaded += p.stat().st_size
        except UploadRefused as e:
            out.refused[key] = str(e)
    if out.complete:
        for name in (EXPORT_NAME, MANIFEST_NAME):
            if dry_run:
                policy.check("manifest", ds)
            else:
                store.put_file(b / name, pre + name, "manifest", ds)
            out.uploaded.append(pre + name)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Upload an export bundle to a PRIVATE Hugging Face repository (derived data is withheld unless its licence was reviewed)")
    ap.add_argument("--bundle", required=True, help="the output directory of `export`")
    ap.add_argument("--hf-repo", required=True, help="owner/name")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded; contacts nothing")
    ap.add_argument("--expect-manifest-sha256", default=None, help="the hash `export` printed for MANIFEST.sha256")
    a = ap.parse_args(argv)
    from ..storage.base import UploadPolicy
    try:
        store = _NullStore() if a.dry_run else make_hf_store(a.hf_repo, policy=UploadPolicy.default())
        rep = publish_bundle(a.bundle, store, prefix=a.prefix, dry_run=a.dry_run, expect_manifest_sha256=a.expect_manifest_sha256)
    except (ConfigError, DependencyUnavailable, IntegrityError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rep.to_dict(), indent=1))
    return 0 if rep.complete else 2


class _NullStore(ArtifactStore):
    """Dry-run stand-in: nothing is ever sent (``publish_bundle(dry_run=True)`` does not call it, but the type is required)."""
    name = "null"

    def put_file(self, local, key, category="checkpoint", datasets=()):                  # pragma: no cover - never called in a dry run
        raise AssertionError("a dry run must not upload")

    def get_file(self, key, local):                                                         # pragma: no cover
        raise AssertionError("no")

    def exists(self, key):                                                                  # pragma: no cover
        return False

    def list(self, prefix=""):                                                              # pragma: no cover
        return []
