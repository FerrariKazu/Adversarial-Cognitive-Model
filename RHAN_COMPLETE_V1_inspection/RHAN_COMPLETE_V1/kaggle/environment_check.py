#!/usr/bin/env python3
"""Runnable wrapper for `rhan.kaggle.environment_check` (see kaggle/README.md).  `python kaggle/environment_check.py --help`"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.kaggle.environment_check import main                                       # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main())
