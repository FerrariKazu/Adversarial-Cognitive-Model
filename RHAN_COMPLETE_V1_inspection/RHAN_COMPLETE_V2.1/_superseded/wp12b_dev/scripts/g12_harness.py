#!/usr/bin/env python3
"""Run the G12 fixture harness (DRAFT): split, relation head, baselines B0-B4, verdict.

Scope is always ``smoke`` and ``counts_as_evidence = False``.  No threshold is
frozen, so the G12 gate verdict is BLOCKED.  This is a mechanics check on a
generated fixture, not an experiment on real data.
"""
from __future__ import annotations

import argparse
import sys

from rhan.compositional.harness import render_summary, run_fixture_harness


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-scenes", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--source", choices=("attributes", "toy"), default="attributes")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    if a.source == "toy":
        from g12_pilot import main as pilot_main
        # forward a sensible subset
        fwd = ["--seed", str(a.seed), "--n-scenes", str(a.n_scenes), "--steps", str(a.steps)]
        if a.out:
            fwd += ["--out", a.out]
        return pilot_main(fwd)
    payload = run_fixture_harness(seed=a.seed, n_scenes=a.n_scenes, steps=a.steps, n_boot=a.n_boot, out_path=a.out)
    print(render_summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
