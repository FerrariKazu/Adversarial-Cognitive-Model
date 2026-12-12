#!/usr/bin/env python3
"""Pre-register the gate thresholds for a run (before its S1 starts).

  python scripts/freeze_thresholds.py --run-dir /kaggle/working/rhan_runs/rhan-kaggle-v3 [--spec configs/prereg/gate_thresholds_v2.json --also configs/prereg/g8_margins_v2.json]
  python -m rhan.orchestration.cli validate --run-dir ... --specs /kaggle/working/rhan_runs/rhan-kaggle-v3/prereg/frozen_specs.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhan.orchestration.prereg import freeze                       # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--spec", default=str(Path(__file__).resolve().parents[1] / "configs" / "prereg" / "gate_thresholds_v2.json"))
    ap.add_argument("--also", action="append", default=[], help="another pre-registered file to freeze with the thresholds (repeatable), e.g. configs/prereg/g8_margins_v2.json")
    ap.add_argument("--who", default="operator")
    ap.add_argument("--allow-after-start", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(freeze(a.run_dir, a.spec, a.who, a.allow_after_start, a.also), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
