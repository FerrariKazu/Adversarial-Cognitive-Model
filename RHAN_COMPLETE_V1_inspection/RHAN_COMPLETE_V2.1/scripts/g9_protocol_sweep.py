#!/usr/bin/env python3
"""Exploratory G9 sweep (never evidence): samples per experiment x protocol, every metric measured UNDER that protocol.

Design cases were used to choose the coverage-first protocol; held-out cases were not.  They are reported separately."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rhan.causal.evaluate import compare_strategies
from rhan.orchestration.stage_causal import (_ci, _seed, calibration, families, out_of_space, outside_cases, outside_cases_heldout,
                                             with_samples)


def _in_space(fams, runs, seed, coverage_first):
    rs = []
    for f in fams:
        cmp = compare_strategies(f.space, f.candidates, ("eig",), n_runs=runs, budget=f.budget, seed=_seed(seed, f.name),
                                 coverage_first=coverage_first)
        rs += list(cmp.of("eig"))
    ident = [r for r in rs if r.kind == "identified"]
    return {"identification_rate": _ci(sum(r.correct for r in rs), len(rs)),
            "false_alarm_rate": _ci(sum(r.kind == "out_of_space" for r in rs), len(rs)),
            "wrong_among_identified": _ci(sum(not r.correct for r in ident), len(ident))}


def _detect(cases, n, runs, seed, coverage_first):
    cases = [dataclasses.replace(c, family=with_samples(c.family, n)) for c in cases]
    o = out_of_space(cases, runs, seed, coverage_first)
    return {"pooled": o["pooled_budget"]["flagged_out_of_space"],
            "cases": {name: e["budget"]["flagged_out_of_space"] for name, e in o["cases"].items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--calibration-runs", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--samples", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    rows = []
    for n in a.samples:
        fams = [with_samples(f, n) for f in families()]
        for coverage_first in (False, True):
            cal = calibration(fams, a.calibration_runs, a.seed, a.n_boot, coverage_first)
            row = {"n_samples_per_experiment": n, "protocol": "coverage_first" if coverage_first else "planner",
                   "in_space": _in_space(fams, a.runs, a.seed, coverage_first),
                   "calibration_abs_z": cal["max_abs_z"], "calibration_abs_z_ci": cal["max_abs_z_ci"],
                   "design_cases": _detect(outside_cases(), n, a.runs, a.seed, coverage_first),
                   "heldout_cases": _detect(outside_cases_heldout(), n, a.runs, a.seed, coverage_first)}
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"counts_as_evidence": False, "runs": a.runs, "calibration_runs": a.calibration_runs,
                                   "seed": a.seed, "rows": rows}, indent=2, sort_keys=True), encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
