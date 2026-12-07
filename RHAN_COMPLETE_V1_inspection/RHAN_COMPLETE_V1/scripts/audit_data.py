#!/usr/bin/env python3
"""Encoder-free data audit and partition preview: counts, class coverage, rights, and the partition hash S0 will reproduce - before any GPU time is spent.

  python scripts/audit_data.py --config configs/integrated/kaggle_t4x2.yaml --run-dir /kaggle/working/run

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli audit-data ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["audit-data", *sys.argv[1:]]))
