#!/usr/bin/env python3
"""Re-hash a bundle, an archive or a whole run directory against its manifests (read-only).  Detects edited, missing and unlisted files.

  python scripts/verify_artifacts.py --run-dir runs/smoke
  python scripts/verify_artifacts.py --target export.tar.gz

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli verify-artifacts ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["verify-artifacts", *sys.argv[1:]]))
