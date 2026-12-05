"""Colab bootstrap + eval runner for G5 dev-pilot expansion.

Run this file top-to-bottom in a single Colab cell, OR copy the numbered
sections into separate cells. It assumes the Drive layout documented in the
G5_DEV_PILOT_EXPANSION_EXECUTION_STATUS / Colab playbook:

  MyDrive/RHAN/manifests/      <- 6 JSON manifests (uploaded)
  MyDrive/RHAN/features/       <- features dir (454 MB, uploaded)
  MyDrive/RHAN/checkpoints/rhan_head_trained.pt
  MyDrive/RHAN/expansion/      <- empty output dir

It force-clones the `rhan-exp` branch (which contains rhan_atlas; the default
`main` branch does not), verifies imports, wires Drive data into the clone via
symlinks/copies, and runs scripts/g5_eval_expansion.py.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/content/repo")
DRIVE = Path("/content/drive/MyDrive/RHAN")

# ---------------------------------------------------------------- cell 1 --
# Force a clean clone of rhan-exp (default branch `main` lacks rhan_atlas).
if REPO.exists():
    shutil.rmtree(REPO)
subprocess.run(
    ["git", "clone", "-b", "rhan-exp",
     "https://github.com/FerrariKazu/Adversarial-Cognitive-Model.git",
     str(REPO)],
    check=True,
)
assert (REPO / "rhan_atlas" / "data" / "__init__.py").is_file(), "rhan_atlas.data missing after clone"
sys.path.insert(0, str(REPO))
import rhan_atlas.data  # noqa: F401
print("cell1: clone OK, rhan_atlas importable")

# ---------------------------------------------------------------- cell 2 --
# Mount Drive (idempotent).
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except Exception as e:
    print("drive mount skipped/already mounted:", e)

# Symlink features so manifest-relative paths resolve.
feat_link = REPO / "data" / "g5_development" / "features"
feat_link.parent.mkdir(parents=True, exist_ok=True)
if feat_link.exists() or feat_link.is_symlink():
    if feat_link.is_symlink() or feat_link.is_file():
        feat_link.unlink()
    else:
        shutil.rmtree(feat_link)
os.symlink(DRIVE / "features", feat_link)

# Copy (overwrite) the 6 manifests into the repo's validation dir.
val_dir = REPO / "RHAN-ATLAS" / "14_VALIDATION"
val_dir.mkdir(parents=True, exist_ok=True)
for mf in (DRIVE / "manifests").glob("*.json"):
    shutil.copy2(mf, val_dir / mf.name)

# Symlink checkpoint.
ckpt_dir = REPO / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)
ckpt_link = ckpt_dir / "rhan_head_trained.pt"
if ckpt_link.exists() or ckpt_link.is_symlink():
    ckpt_link.unlink()
os.symlink(DRIVE / "checkpoints" / "rhan_head_trained.pt", ckpt_link)

# Output dir.
out_dir = DRIVE / "expansion"
out_dir.mkdir(parents=True, exist_ok=True)

print("cell2: drive wired")
print("  features symlink:", feat_link, "->", feat_link.resolve() if feat_link.is_symlink() else feat_link)
print("  ckpt symlink:   ", ckpt_link, "->", ckpt_link.resolve() if ckpt_link.is_symlink() else ckpt_link)
print("  manifests:      ", len(list((DRIVE / "manifests").glob("*.json"))))

# ---------------------------------------------------------------- cell 4 --
def _find(vd, *candidates):
    for c in candidates:
        p = vd / c
        if p.is_file():
            return str(p)
    # fallback: glob by suffix
    for c in candidates:
        for p in vd.glob("*" + c.split("G5_")[-1] if "G5_" in c else c):
            return str(p)
    return str(vd / candidates[0])

# Clear any stale env vars from a previous run in the same kernel.
for _k in ("PILOT_FEAT", "PILOT_ANN", "PILOT_MANIFEST", "DEV_FEAT", "DEV_ANN", "MODELSEL"):
    os.environ.pop(_k, None)

def _find(vd, *candidates, glob_hint=None):
    # 1. exact candidate names
    for c in candidates:
        p = vd / c
        if p.is_file():
            return str(p)
    # 2. any file matching a hint substring
    if glob_hint:
        for p in sorted(vd.glob("*.json")):
            if glob_hint.lower() in p.name.lower():
                return str(p)
    # 3. last resort: first candidate name (will error clearly)
    return str(vd / candidates[0])

os.environ["PILOT_FEAT"] = _find(val_dir,
    "G5_R3C_PILOT_FEATURES_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_FEATURES_MANIFEST.json",
    glob_hint="FEATURES_MANIFEST")
os.environ["PILOT_ANN"] = _find(val_dir,
    "G5_R3C_PILOT_ANNOTATION_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_ANNOTATION_MANIFEST.json",
    glob_hint="ANNOTATION_MANIFEST")
os.environ["PILOT_MANIFEST"] = _find(val_dir,
    "G5_R3C_PILOT_ACQUISITION.json",
    "G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_MANIFEST.json",
    glob_hint="ACQUISITION")
os.environ["DEV_FEAT"] = _find(val_dir, "G5_DEV_FEATURES_MANIFEST.json", glob_hint="DEV_FEATURES")
os.environ["DEV_ANN"] = _find(val_dir, "G5_DEV_ANNOTATION_MANIFEST_ALL.json", glob_hint="ANNOTATION_MANIFEST_ALL")
os.environ["MODELSEL"] = _find(val_dir, "G5_R3_MODEL_SELECTION_MANIFEST.json", glob_hint="MODEL_SELECTION")

# Print resolved paths so mismatches are visible.
for _k in ("PILOT_FEAT", "PILOT_ANN", "PILOT_MANIFEST", "DEV_FEAT", "DEV_ANN", "MODELSEL"):
    print(f"  {_k}: {os.environ[_k]}")
os.environ.setdefault("CKPT", str(ckpt_link))
os.environ.setdefault("T", "0.4385987576976335")
os.environ.setdefault("OUT", str(out_dir / "G5_DEV_PILOT_EXPANSION_EVAL.json"))

# Run eval.
result = subprocess.run(
    [sys.executable, str(REPO / "scripts" / "g5_eval_expansion.py")],
    cwd=str(REPO),
)
print("cell4: eval exit code", result.returncode)
if result.returncode != 0:
    raise SystemExit(result.returncode)

# ---------------------------------------------------------------- cell 5 --
import json
out = Path(os.environ["OUT"])
data = json.loads(out.read_text())
print("cell5: eval written to", out)
# Print the decision-relevant summary if present.
for key in ("delta1_lcb95", "delta2_lcb95", "delta2_mean", "n_pilot", "decision"):
    if key in data:
        print(f"  {key}: {data[key]}")
