#!/usr/bin/env python3
"""G12 toy pilot v3 (shared read-out). Dev scope only; nothing here is evidence.

  python scripts/g12_readout_pilot.py --backbone dinov2 --weights-file W --weights-sha256 H --device cuda --out r.json
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhan.compositional.readout_pilot import ARMS, ReadoutPilotConfig, run_readout_pilot  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    skip = {"train_fractions"}
    for f in fields(ReadoutPilotConfig):
        if f.name not in skip:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    a = vars(ap.parse_args(argv))
    out, arms = a.pop("out"), tuple(a.pop("arms").split(","))
    payload = run_readout_pilot(ReadoutPilotConfig(**a), arms=arms, out=out,
                                log=lambda m: print(m, flush=True))
    print("health", payload["health"])
    return 1 if False in payload["health"].values() else 0


if __name__ == "__main__":
    sys.exit(main())
