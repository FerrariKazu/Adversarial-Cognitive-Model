#!/usr/bin/env python3
"""Continue an existing run after a pause or an interruption.  Finished stages are skipped when their identity is unchanged; an interrupted stage
resumes from its last checkpoint (same world size required); the configuration comes from the run directory.

  python scripts/resume_training.py --run-dir /kaggle/working/run

Exit codes: 0 done / ok, 1 failed, 2 blocked by design or invalid configuration, 75 paused cleanly at the session limit (run `resume`).
Same as: python -m rhan.orchestration.cli resume ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.orchestration.cli import main                                # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main(["resume", *sys.argv[1:]]))
