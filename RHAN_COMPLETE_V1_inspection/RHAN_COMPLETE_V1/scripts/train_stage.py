#!/usr/bin/env python3
"""Train one stage (its inputs must already be DONE):

  python scripts/train_stage.py S5 --config configs/integrated/kaggle_t4x2.yaml --run-dir /kaggle/working/run

Without a stage id the whole pipeline runs (same as the `train` command).

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli train --stages <STAGE> ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main((["train", "--stages", sys.argv[1], *sys.argv[2:]] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else ["train", *sys.argv[1:]])))
