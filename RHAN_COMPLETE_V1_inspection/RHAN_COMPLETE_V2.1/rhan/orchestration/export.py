"""Export bundles and artifact verification.

``build_export`` copies a finished (or partly finished) run into a self-describing directory:

    <out>/files/...          the artifacts, same relative paths as in the run directory
    <out>/EXPORT.json        what was included and what was WITHHELD (and why), run identity, stage and gate statuses, caveats
    <out>/MANIFEST.sha256    ``sha256sum``-format lines for every file of the bundle except itself (verify with ``sha256sum -c`` or ``verify-artifacts``)

Data rights come first.  Every file is classified into an artifact category (``rhan.storage.base.CATEGORIES``) and the category is checked
against ``UploadPolicy`` for the run's dataset: derived categories (checkpoints, features, logits, predictions, ledgers) are WITHHELD unless the
dataset's rights were reviewed and allow derived uploads; raw images are never part of a run directory and are refused unconditionally.  A file
that matches no rule is treated as the strictest derived category, not as harmless.  Withholding is reported, never silent.

``verify_bundle`` re-hashes a bundle against its MANIFEST; ``verify_run_dir`` is the read-only audit of a run directory (output hashes, evidence digests,
stale stages, stage configs against the stored run config).  ``build_export`` runs that audit on the source first and refuses a run that fails it.
"""
from __future__ import annotations

import fnmatch
import json
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.errors import IntegrityError
from ..core.hashing import atomic_write_text, sha256_file
from ..storage.base import CATEGORIES, UploadPolicy, UploadRefused
from .configs import RunConfig
from .context import STAGE_ORDER, RunLayout, StageStatus, to_jsonable, verify_outputs

MANIFEST_NAME = "MANIFEST.sha256"
EXPORT_NAME = "EXPORT.json"

# first match wins; patterns are fnmatch patterns on the posix path relative to the run directory
RULES: Tuple[Tuple[str, str], ...] = (
    # an image or video file in a run directory is dataset content until proven otherwise (these patterns are matched case-insensitively)
    ("*.jpg", "raw_images"), ("*.jpeg", "raw_images"), ("*.png", "raw_images"), ("*.bmp", "raw_images"), ("*.webp", "raw_images"), ("*.tif", "raw_images"),
    ("*.tiff", "raw_images"), ("*.gif", "raw_images"), ("*.heic", "raw_images"), ("*.heif", "raw_images"), ("*.ppm", "raw_images"), ("*.pgm", "raw_images"),
    ("*.exr", "raw_images"), ("*.mp4", "raw_images"), ("*.mov", "raw_images"), ("*.avi", "raw_images"), ("*.mkv", "raw_images"), ("*.webm", "raw_images"),
    ("RUN.json", "config"), ("run_config.json", "config"), ("sessions.jsonl", "logs"), ("sessions.md", "logs"),
    ("stages/*/manifest.json", "manifest"), ("stages/*/stage_config.json", "config"), ("stages/*/log.jsonl", "logs"),
    ("stages/S0_features/viewdata/*", "feature_cache"),
    ("stages/*/logits*.npy", "logits"), ("stages/*/predictions*", "predictions"),
    ("stages/*/*features*.npy", "feature_cache"), ("stages/*/id_codes.npy", "feature_cache"), ("stages/*/boxes.npy", "feature_cache"),
    ("stages/*/centroids.npy", "feature_cache"), ("stages/*/visibility.npy", "feature_cache"), ("stages/*/*.npy", "feature_cache"), ("stages/*/*.npz", "feature_cache"),
    ("stages/*/*.pt", "checkpoint"), ("stages/*/world/*", "checkpoint"), ("stages/*/ens_member*", "checkpoint"),
    ("stages/*/dependence.json", "checkpoint"), ("stages/*/calibrator.json", "checkpoint"), ("stages/*/error_predictor.json", "checkpoint"),
    ("stages/*/shift*.json", "checkpoint"), ("stages/*/ensemble.json", "metrics"), ("stages/*/*ledger*", "ledger"), ("stages/*/demo/*ledger*", "ledger"),
    ("stages/*/cee_log.jsonl", "ledger"), ("stages/*/*.jsonl", "ledger"),
    ("gates/*", "report"), ("evaluation/*", "report"), ("evaluation/*/*", "report"), ("evaluation/*/*/*", "report"), ("preflight/*", "report"),
    ("audit/*", "report"), ("vault/*", "report"),
    ("stages/*/*.json", "metrics"), ("stages/*/*/*.json", "metrics"),
)
SKIP_PATTERNS = ("export/*", "stages/_superseded/*", "*/_work/*", "*.tmp", "*.tmp.*", "*/__pycache__/*")
TRAINING_STATE = ("stages/*/ckpt*/*",)
CAVEATS = ("every number in this bundle is a measurement of an UNVALIDATED pipeline at the scope stated in EXPORT.json; scope 'smoke' is a plumbing check on a synthetic or "
           "stand-in route and says nothing about real images",
           "gate verdicts here are development verdicts (counts_as_evidence = false) unless a final-test report from the vault is included",
           "the open blockers listed in EXPORT.json (BLOCKERS.md) apply to every claim in this bundle")


def classify(rel: str) -> Tuple[str, str]:
    """-> (category, rule).  Unmatched files get the strictest derived category."""
    low = rel.lower()
    for pat, cat in RULES:
        if fnmatch.fnmatchcase(low if cat == "raw_images" else rel, pat):
            return cat, pat
    return "checkpoint", "default: unmatched files are treated as derived (strictest)"


def _is(rel: str, pats: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) for p in pats)


@dataclass
class ExportResult:
    out_dir: Path
    included: Dict[str, int] = field(default_factory=dict)
    withheld: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    n_files: int = 0
    manifest_sha256: str = ""
    archive: Optional[Path] = None


def _dataset_id(layout: RunLayout) -> str:
    p = layout.stage_dir("S0") / "audit.json"
    if p.exists():
        a = json.loads(p.read_text(encoding="utf-8"))
        return str((a.get("rights") or {}).get("dataset_id") or (a.get("source") or {}).get("dataset_id") or "unknown")
    return "unknown"


def build_export(run_dir: str | Path, out_dir: str | Path, *, categories: Optional[Sequence[str]] = None, include_training_state: bool = False,
                 allow_unreviewed: bool = False, archive: bool = False, policy: Optional[UploadPolicy] = None, allow_failed_audit: bool = False) -> ExportResult:
    """Copy a run into an export bundle (see the module docstring).  ``allow_unreviewed`` is the loud, explicit override for a licence the person has
    reviewed themselves; it never lifts the refusal of raw images.  A bundle gets a valid MANIFEST whatever it contains, so the SOURCE run is audited
    first (``verify_run_dir``): a run whose outputs, configuration or evidence were changed after the fact is refused unless ``allow_failed_audit`` is
    set, and the audit result is written into EXPORT.json either way."""
    layout = RunLayout(run_dir)
    if layout.read_run() is None:
        raise IntegrityError(f"{run_dir} is not a run directory (no RUN.json)")
    source_audit = verify_run_dir(layout.root)
    if not source_audit["ok"] and not allow_failed_audit:
        raise IntegrityError(f"the run directory fails its own audit and is not exported ({len(source_audit['issues'])} issue(s); first: {source_audit['issues'][0]}); recompute the "
                             "affected stage (`train --force`) or pass allow_failed_audit=True / --allow-failed-audit to export it with the failure recorded in EXPORT.json")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise IntegrityError(f"{out} already exists and is not empty: exports are never merged into an existing bundle")
    cats = tuple(categories) if categories else tuple(c for c in CATEGORIES if c != "raw_images")
    bad = set(cats) - set(CATEGORIES)
    if bad:
        raise IntegrityError(f"unknown export categories {sorted(bad)}; known: {list(CATEGORIES)}")
    pol = policy or UploadPolicy.default()
    pol = UploadPolicy(dict(pol.rights), pol.derived_categories, allow_unreviewed=allow_unreviewed or pol.allow_unreviewed)
    ds = _dataset_id(layout)
    res = ExportResult(out)
    verdict: Dict[str, Optional[str]] = {}
    for c in cats:
        try:
            pol.check(c, [ds])
            verdict[c] = None
        except UploadRefused as e:
            verdict[c] = str(e)
    files: List[Tuple[str, Path, str]] = []
    root = layout.root
    # an export is never exported again: a directory holding a bundle's MANIFEST.sha256 is skipped whole (wherever the person put it)
    bundles = [m.parent.relative_to(root).as_posix() + "/" for m in root.rglob(MANIFEST_NAME) if m.parent != root]
    for p in sorted(root.rglob("*")):
        if p.is_symlink():                                                                   # a link may point anywhere on the machine: never followed, never copied
            res.withheld.setdefault("symlinks", {"reason": "symbolic links are never followed or exported", "files": 0, "bytes": 0})["files"] += 1
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _is(rel, SKIP_PATTERNS) or any(rel.startswith(b) for b in bundles):
            continue
        if _is(rel, TRAINING_STATE) and not include_training_state:
            res.withheld.setdefault("training-state", {"reason": "resumable optimizer/scheduler state is not an artifact (pass --include-training-state)", "files": 0, "bytes": 0})
            res.withheld["training-state"]["files"] += 1
            res.withheld["training-state"]["bytes"] += p.stat().st_size
            continue
        cat, _rule = classify(rel)
        if cat == "raw_images":
            w = res.withheld.setdefault(cat, {"reason": "raw dataset images are never uploaded by RHAN, whatever the rights review says", "files": 0, "bytes": 0})
        elif cat not in cats:
            w = res.withheld.setdefault(cat, {"reason": "category not selected for this export", "files": 0, "bytes": 0})
        elif verdict.get(cat):
            w = res.withheld.setdefault(cat, {"reason": verdict[cat], "files": 0, "bytes": 0})
        else:
            files.append((rel, p, cat))
            continue
        w["files"] += 1
        w["bytes"] += p.stat().st_size
    lines: List[str] = []
    (out / "files").mkdir(parents=True, exist_ok=True)
    for rel, src, cat in files:
        dst = out / "files" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        h = sha256_file(dst)
        if h != sha256_file(src):
            raise IntegrityError(f"copy verification failed for {rel}")
        res.included[cat] = res.included.get(cat, 0) + 1
        lines.append(f"{h}  files/{rel}")
    run = layout.read_run() or {}
    gates = {}
    sp = layout.gates_dir / "SUMMARY.json"
    if sp.exists():
        gates = json.loads(sp.read_text(encoding="utf-8"))
    from ..evaluation.blockers import BLOCKERS
    meta = {"run": {k: run.get(k) for k in ("name", "seed", "config_hash")}, "dataset_id": ds, "scope": (layout.load_manifest("S0") or {}).get("scope"),
            "source_audit": {"ok": source_audit["ok"], "checked": source_audit["checked"], "issues": source_audit["issues"][:50]},
            "stages": layout.summary(), "gate_summary": gates, "included_by_category": dict(sorted(res.included.items())),
            "withheld": dict(sorted(res.withheld.items())), "upload_policy": {"allow_unreviewed": pol.allow_unreviewed, "dataset_rights": {
                k: {"licence": v.licence, "allow_derived_upload": v.allow_derived_upload} for k, v in pol.rights.items()}},
            "open_blockers": dict(BLOCKERS), "caveats": list(CAVEATS), "n_files": len(files)}
    atomic_write_text(out / EXPORT_NAME, json.dumps(to_jsonable(meta), indent=2, sort_keys=True, allow_nan=False))
    lines.append(f"{sha256_file(out / EXPORT_NAME)}  {EXPORT_NAME}")
    text = "\n".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])) + "\n"
    atomic_write_text(out / MANIFEST_NAME, text)
    res.n_files = len(lines)
    res.manifest_sha256 = sha256_file(out / MANIFEST_NAME)
    if archive:
        res.archive = _archive(out)
    return res


def _archive(out: Path) -> Path:
    """Deterministic tar.gz (sorted members, zeroed times, owners and permission bits) next to the bundle, with a sha256 file."""
    import gzip
    import io
    tar_path = out.with_suffix(".tar.gz") if out.suffix == "" else Path(str(out) + ".tar.gz")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(out.rglob("*")):
            ti = tf.gettarinfo(str(p), arcname=f"{out.name}/{p.relative_to(out).as_posix()}")
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            ti.mode = 0o644 if p.is_file() else 0o755                                  # the umask of the machine that built it must not change the bytes
            if p.is_file():
                with open(p, "rb") as f:
                    tf.addfile(ti, f)
            else:
                tf.addfile(ti)
    with open(tar_path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(buf.getvalue())
    atomic_write_text(Path(str(tar_path) + ".sha256"), f"{sha256_file(tar_path)}  {tar_path.name}\n")
    return tar_path


# ------------------------------------------------------------------------------------------------------------------ verification
def verify_bundle(bundle: str | Path, allow_extra: bool = False, expect_manifest_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Re-hash every file named in MANIFEST.sha256; report missing files, hash mismatches and files the manifest does not know.

    A manifest vouches for its own bundle only: someone who edits a file can edit the manifest line too.  ``expect_manifest_sha256`` is the hash of
    MANIFEST.sha256 itself as REPORTED when the bundle was built (``export`` prints it); recording it somewhere the bundle does not live is what
    makes the check external."""
    b = Path(bundle)
    mp = b / MANIFEST_NAME
    if not mp.exists():
        return {"ok": False, "kind": "bundle", "issues": [f"{MANIFEST_NAME} not found in {b}"], "checked": 0}
    issues: List[str] = []
    if expect_manifest_sha256 is not None and sha256_file(mp) != expect_manifest_sha256.strip().lower():
        issues.append(f"{MANIFEST_NAME} does not have the expected hash (it was changed after the export reported its hash)")
    listed: Dict[str, str] = {}
    for ln in mp.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            h, rel = ln.split("  ", 1)
        except ValueError:
            issues.append(f"malformed manifest line: {ln[:60]!r}")
            continue
        if rel.startswith("/") or ".." in Path(rel).parts or "\\" in rel:
            issues.append(f"unsafe path in manifest (must stay inside the bundle): {rel[:80]!r}")
            continue
        if rel in listed:
            issues.append(f"duplicate manifest entry: {rel}")
        listed[rel] = h
    for rel, h in sorted(listed.items()):
        p = b / rel
        if not p.is_file():
            issues.append(f"missing: {rel}")
        elif sha256_file(p) != h:
            issues.append(f"hash mismatch: {rel}")
    if not allow_extra:
        for p in sorted(b.rglob("*")):
            rel = p.relative_to(b).as_posix()
            if p.is_file() and rel != MANIFEST_NAME and rel not in listed:
                issues.append(f"not in manifest: {rel}")
    return {"ok": not issues, "kind": "bundle", "issues": issues, "checked": len(listed)}


def verify_run_dir(run_dir: str | Path) -> Dict[str, Any]:
    """Read-only audit: output hashes of every finished stage, stale stages, stage configs against the stored run config, run identity."""
    layout = RunLayout(run_dir)
    issues: List[str] = []
    run = layout.read_run()
    if run is None:
        return {"ok": False, "kind": "run", "issues": ["RUN.json missing"], "checked": 0, "stages": {}}
    cfg = None
    cp = layout.root / "run_config.json"
    if cp.exists():
        cfg = RunConfig.from_dict(json.loads(cp.read_text(encoding="utf-8")))
        if cfg.identity_hash() != run.get("config_hash") or cfg.seed != run.get("seed"):
            issues.append("run_config.json does not match the identity recorded in RUN.json")
    else:
        issues.append("run_config.json missing")
    checked = 0
    for sid in STAGE_ORDER:
        m = layout.load_manifest(sid)
        if m is None:
            continue
        sdir = layout.stage_dir(sid)
        if m["status"] in (StageStatus.DONE.value, StageStatus.BLOCKED.value):
            for p in verify_outputs(sdir, m.get("outputs", {})):
                issues.append(f"{sid}: {p}")
            checked += len(m.get("outputs", {}))
        if not layout.evidence_intact(sid):
            issues.append(f"{sid}: manifest.json metrics/invariants/claims were modified after it was written (evidence digest mismatch)")
        if layout.status(sid) == StageStatus.STALE:
            issues.append(f"{sid}: STALE (an upstream stage changed after it ran)")
        cf = sdir / "stage_config.json"
        if not cf.exists():
            issues.append(f"{sid}: stage_config.json missing")
        elif cfg is not None:
            stored = json.loads(cf.read_text(encoding="utf-8"))
            if stored != json.loads(json.dumps(cfg.stage_config(sid).to_dict(), default=list)):
                issues.append(f"{sid}: stage_config.json differs from run_config.json (config edited after the stage ran)")
    return {"ok": not issues, "kind": "run", "issues": issues, "checked": checked, "stages": layout.summary()}


def verify_target(target: str | Path, allow_extra: bool = False, expect_manifest_sha256: Optional[str] = None) -> Dict[str, Any]:
    """A bundle (has MANIFEST.sha256), a run directory (has RUN.json), or a .tar.gz with its .sha256 sidecar.

    For an archive the externally recorded hash (``expect_manifest_sha256``) is compared with the ARCHIVE's own sha256 (the sidecar sits next to the
    archive, so it protects against corruption, not against someone replacing both)."""
    t = Path(target)
    if t.is_file() and t.name.endswith(".tar.gz"):
        side = Path(str(t) + ".sha256")
        if not side.exists():
            return {"ok": False, "kind": "archive", "issues": [f"{side.name} not found"], "checked": 0}
        parts = side.read_text(encoding="utf-8").split()
        if not parts:
            return {"ok": False, "kind": "archive", "issues": [f"{side.name} is empty"], "checked": 0}
        have = sha256_file(t)
        issues: List[str] = [] if have == parts[0] else [f"hash mismatch: {t.name}"]
        if expect_manifest_sha256 is not None and have != expect_manifest_sha256.strip().lower():
            issues.append(f"{t.name} does not have the expected sha256")
        return {"ok": not issues, "kind": "archive", "issues": issues, "checked": 1}
    if (t / MANIFEST_NAME).exists():
        return verify_bundle(t, allow_extra, expect_manifest_sha256)
    if (t / "RUN.json").exists():
        return verify_run_dir(t)
    return {"ok": False, "kind": "unknown", "issues": [f"{t} is neither an export bundle ({MANIFEST_NAME}) nor a run directory (RUN.json)"], "checked": 0}
