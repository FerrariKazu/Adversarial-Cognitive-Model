#!/usr/bin/env python3
"""Fail if a built wheel/sdist contains forbidden content (WP04).

Usage: python scripts/check_wheel_clean.py <path-to-wheel-or-sdist>
"""

from __future__ import annotations

import re
import sys
import zipfile
import tarfile
from pathlib import Path

FORBIDDEN_SUFFIXES = (".npz", ".pt", ".safetensors", ".ckpt", ".bin")
FORBIDDEN_NAME_PATTERNS = (
    re.compile(r"(^|/)results", re.IGNORECASE),
    re.compile(r"(^|/)cache", re.IGNORECASE),
    re.compile(r"(^|/)runs?/", re.IGNORECASE),
    re.compile(r"(^|/)weights", re.IGNORECASE),
)
FORBIDDEN_SECRETS = (
    "HF_TOKEN", "KAGGLE_KEY", "NVIDIA_API_KEY", "SECRET",
)
MAX_FILE_BYTES = 5 * 1024 * 1024

# Resources that must be present in a valid wheel/sdist.
EXPECTED_RESOURCES = (
    "rhan/py.typed",
    "rhan/evidence/fixtures/stage1b/",
    "rhan/replay/viewer_assets/",
)


def _names(path: Path):
    if path.suffix == ".whl" or path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                yield info.filename, info.file_size
    elif path.suffix in (".tar", ".gz", ".tgz") or ".tar.gz" in path.name:
        with tarfile.open(path, "r:*") as t:
            for m in t.getmembers():
                if m.isfile():
                    yield m.name, m.size
    else:
        raise SystemExit(f"unsupported artifact: {path}")


def check(path: Path) -> int:
    problems = []
    collected = list(_names(path))
    names = [n for n, _ in collected]
    for name, size in collected:
        low = name.lower()
        if any(low.endswith(s) for s in FORBIDDEN_SUFFIXES):
            problems.append(f"forbidden suffix: {name}")
        if any(p.search(name) for p in FORBIDDEN_NAME_PATTERNS):
            problems.append(f"forbidden path: {name}")
        if size > MAX_FILE_BYTES:
            problems.append(f"too large ({size} bytes): {name}")
        for secret in FORBIDDEN_SECRETS:
            if secret in name:
                problems.append(f"secret-like name: {name}")
    for res in EXPECTED_RESOURCES:
        # sdist members carry a top-level ``rhan-<version>/`` prefix; accept both layouts
        if not any(n == res or n.startswith(res) or ("/" + res) in n for n in names):
            problems.append(f"missing expected resource: {res}")
    if problems:
        print("FAIL: wheel/sdist is not clean:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 1
    print(f"OK: {path} is clean")
    return 0


def main(argv=None):
    if not argv:
        print("usage: check_wheel_clean.py <artifact>", file=sys.stderr)
        return 2
    return check(Path(argv[0]))


if __name__ == "__main__":
    import sys as _sys
    raise SystemExit(main(_sys.argv[1:]))
