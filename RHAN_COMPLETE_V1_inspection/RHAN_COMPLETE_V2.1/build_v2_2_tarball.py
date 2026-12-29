#!/usr/bin/env python3
"""Build "RHAN COMPLETE V2.2.tar" from the library directory, using the manifest as the file list.

Run it from inside the library directory (the one that holds rhan/, scripts/, MANIFEST.sha256):

    cd "/home/ferrarikazu/Adversarial Cognitive Model/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V2.1"
    python3 build_v2_2_tarball.py            # dry run: checks everything, writes nothing
    python3 build_v2_2_tarball.py --build    # bumps the version to 2.2.0, regenerates the manifest, writes the tarball

What it does, in order (it stops at the first problem):
  1. refuses to run if the manifest does not match the files on disk (run scripts/make_manifest.py first, or use --build, which does it);
  2. with --build: sets rhan.__version__ to 2.2.0 (the single version source), regenerates the manifest, checks it;
  3. verifies every file listed in MANIFEST.sha256 against its recorded SHA-256;
  4. writes "RHAN COMPLETE V2.2.tar" one directory up (next to the library folder) with the top-level folder RHAN_COMPLETE_V2.2/,
     containing exactly the manifest's files plus the two manifest files, and prints the tarball's SHA-256 (keep that outside the tree).
Nothing is committed, pushed or uploaded. The tarball contains no run outputs, no weights and no caches.
"""
import argparse
import hashlib
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOP = "RHAN_COMPLETE_V2.2"
OUT = ROOT.parent / "RHAN COMPLETE V2.2.tar"
LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(*cmd: str) -> str:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="bump version, regenerate the manifest and write the tarball (default: dry run)")
    a = ap.parse_args()

    init = ROOT / "rhan" / "__init__.py"
    if a.build:
        s = init.read_text(encoding="utf-8")
        if '__version__ = "2.2.0"' not in s:
            if s.count('__version__ = "2.1.0"') != 1:
                sys.exit("unexpected __version__ line in rhan/__init__.py; not changed")
            init.write_text(s.replace('__version__ = "2.1.0"', '__version__ = "2.2.0"'), encoding="utf-8", newline="")
            print("version set to 2.2.0")
        print(run(sys.executable, "scripts/make_manifest.py").strip().splitlines()[0])
    out = run(sys.executable, "scripts/make_manifest.py", "--check").strip()
    print("manifest check:", out.splitlines()[-1])

    files = []
    for line in (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            files.append((m.group(2), m.group(1).lower()))
    if len(files) < 100:
        sys.exit(f"MANIFEST.sha256 parsed to only {len(files)} files; its format is not what this script expects")
    bad = [(rel, "missing") if not (ROOT / rel).is_file() else (rel, "hash differs") for rel, h in files
           if not (ROOT / rel).is_file() or sha256(ROOT / rel) != h]
    if bad:
        sys.exit(f"{len(bad)} file(s) do not match the manifest, first: {bad[:5]}")
    print(f"verified {len(files)} files against MANIFEST.sha256")

    names = [rel for rel, _ in files]
    for extra in ("MANIFEST.sha256", "IMPLEMENTATION_MANIFEST.md"):
        if extra not in names:
            names.append(extra)
    needed = ("scripts/g8_at_scale.py", "rhan/orchestration/episode_cache.py", "rhan/orchestration/registry.py", "notebooks/00_environment_preflight.ipynb")
    miss = [n for n in needed if n not in names]
    if miss:
        sys.exit(f"expected files are not in the manifest: {miss}")
    if "--stop-rule" not in (ROOT / "scripts" / "g8_at_scale.py").read_text(encoding="utf-8"):
        sys.exit("scripts/g8_at_scale.py has no --stop-rule option: the enforced-stop arm cannot run")
    print("enforced-stop option present; episode checkpoint present; S12/S13 registered:",
          "S12" in (ROOT / "rhan/orchestration/registry.py").read_text(encoding="utf-8"))

    if not a.build:
        print(f"dry run OK: would write {OUT} with {len(names)} files under {TOP}/")
        return 0
    with tarfile.open(OUT, "w") as t:
        for n in sorted(names):
            ti = t.gettarinfo(str(ROOT / n), arcname=f"{TOP}/{n}")
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            with open(ROOT / n, "rb") as f:
                t.addfile(ti, f)
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MiB, {len(names)} files)")
    print("tarball sha256:", sha256(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
