#!/usr/bin/env python3
"""Run the G12 fixture harness or the WP12b toy sanity check (DRAFT).

Default source is the original fixture harness (``--source attributes``): scope
``smoke``, ``counts_as_evidence = False``, no frozen threshold, G12 BLOCKED.
``--source toy`` runs the WP12b toy-image sanity pilot (generated data only).
Neither path is an experiment on real data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(ROOT))

from rhan.compositional.harness import render_summary, run_fixture_harness  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-scenes", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-train-groups-per-rung", type=int, default=8)
    ap.add_argument("--n-eval-groups-per-split", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--source", choices=("attributes", "toy"), default="attributes",
                    help="attributes = original G12 fixture harness (default); toy = WP12b toy sanity pilot")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    if a.source == "toy":
        from rhan.compositional.toy_pilot import ToyPilotConfig, render_toy_summary, run_toy_pilot
        cfg = ToyPilotConfig(seed=a.seed, n_train_groups_per_rung=a.n_train_groups_per_rung,
                             n_eval_groups_per_split=a.n_eval_groups_per_split, image_size=a.image_size,
                             max_steps=a.max_steps, min_steps=1, patience=1, bootstrap_resamples=4)
        payload = run_toy_pilot(cfg)
        print(render_toy_summary(payload))
        if a.out:
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
            print("wrote", out)
        return 0 if payload["sanity"]["ok"] else 1
    payload = run_fixture_harness(seed=a.seed, n_scenes=a.n_scenes, steps=a.steps, n_boot=a.n_boot, out_path=a.out)
    print(render_summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
