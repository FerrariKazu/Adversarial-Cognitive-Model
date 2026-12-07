#!/usr/bin/env python3
"""Build an export bundle (MANIFEST.sha256, EXPORT.json, optional deterministic .tar.gz).  Derived categories are withheld unless the dataset rights
review is declared; raw images are never included.

  python scripts/export_artifacts.py --run-dir runs/smoke --out export --archive

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli export ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["export", *sys.argv[1:]]))
