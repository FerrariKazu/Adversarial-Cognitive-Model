#!/usr/bin/env python3
"""Evaluate the integrated system through the public API on DEV (any size, no retraining) or, once, on the sealed TEST partition through the vault
(needs a FROZEN G10 spec and --confirm-single-look; the look is recorded in a hash-chained ledger).

  python scripts/evaluate.py --run-dir runs/smoke --sequences 40

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli evaluate ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["evaluate", *sys.argv[1:]]))
