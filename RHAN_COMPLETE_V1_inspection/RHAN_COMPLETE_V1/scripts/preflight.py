#!/usr/bin/env python3
"""Check the environment before a run: python, packages, GPUs (NCCL / AMP smoke test on the target machine), disk, RAM, run-directory identity,
data paths, encoder weights pin, upload rights, determinism, open blockers.  `--deep` adds the weights hash, store verification and the extraction resume self-check.

  python scripts/preflight.py --config configs/integrated/kaggle_t4x2.yaml --run-dir /kaggle/working/run --expect-gpus 2 --deep

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli preflight ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["preflight", *sys.argv[1:]]))
