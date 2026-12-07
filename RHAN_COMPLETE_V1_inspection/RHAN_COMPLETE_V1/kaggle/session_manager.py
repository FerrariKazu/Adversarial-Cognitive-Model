#!/usr/bin/env python3
"""Runnable wrapper for `rhan.kaggle.session_manager` (see kaggle/README.md).  `python kaggle/session_manager.py --help`"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without installing the package

from rhan.kaggle.session_manager import main                                       # noqa: E402

if __name__ == "__main__":                                             # the guard matters: multi-process workers re-import this file
    sys.exit(main())
