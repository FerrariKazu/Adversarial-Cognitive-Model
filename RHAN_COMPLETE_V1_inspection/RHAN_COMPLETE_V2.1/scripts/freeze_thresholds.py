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

from rhan.orchestration.prereg import freeze, freeze_addendum      # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--spec", default=str(Path(__file__).resolve().parents[1] / "configs" / "prereg" / "gate_thresholds_v2.json"))
    ap.add_argument("--also", action="append", default=[], help="another pre-registered file to freeze with the thresholds (repeatable), e.g. configs/prereg/g8_margins_v2.json")
    ap.add_argument("--addendum", default=None, help="freeze ONLY these extra gate thresholds (V2 extension gates, e.g. configs/prereg/gate_thresholds_v3_ext.json) into a run that "
                                                       "already has its main freeze, provided the extension stages (S10-S13) have not run")
    ap.add_argument("--addendum-name", default="v2ext")
    ap.add_argument("--addendum-stages", default="S10,S11,S12,S13")
    ap.add_argument("--who", default="operator")
    ap.add_argument("--allow-after-start", action="store_true")
    a = ap.parse_args(argv)
    if a.addendum:
        print(json.dumps(freeze_addendum(a.run_dir, a.addendum, a.addendum_name, tuple(a.addendum_stages.split(",")), a.who), indent=2))
        return 0
    print(json.dumps(freeze(a.run_dir, a.spec, a.who, a.allow_after_start, a.also), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
