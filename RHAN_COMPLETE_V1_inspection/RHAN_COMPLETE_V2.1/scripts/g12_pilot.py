#!/usr/bin/env python3
"""Run the G12 toy-image sanity pilot (WP12b; generated data only, never evidence).

This runs the combination-fraction toy pilot.  It fixes no threshold and the G12
gate stays BLOCKED.  The payload always has ``counts_as_evidence = False``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rhan.compositional.toy_pilot import ToyPilotConfig, render_toy_summary, run_toy_pilot  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-train-groups-per-rung", type=int, default=500)
    ap.add_argument("--n-eval-groups-per-split", type=int, default=200)
    ap.add_argument("--views", type=int, default=1)
    ap.add_argument("--n-objects", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--backbone", choices=("stub", "dinov2"), default="stub")
    ap.add_argument("--weights-file", default="")
    ap.add_argument("--weights-sha256", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--min-steps", type=int, default=10)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--bootstrap-resamples", type=int, default=200)
    ap.add_argument("--collect-predictions", action="store_true")
    ap.add_argument("--include-transductive-diagnostic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cfg = ToyPilotConfig(
        seed=a.seed,
        n_train_groups_per_rung=a.n_train_groups_per_rung,
        n_eval_groups_per_split=a.n_eval_groups_per_split,
        views_per_scene=a.views,
        n_objects=a.n_objects,
        image_size=a.image_size,
        backbone=a.backbone,
        weights_file=a.weights_file,
        weights_sha256=a.weights_sha256,
        device=a.device,
        batch_size=a.batch_size,
        max_steps=a.max_steps,
        min_steps=a.min_steps,
        patience=a.patience,
        bootstrap_resamples=a.bootstrap_resamples,
        collect_predictions=a.collect_predictions,
        include_transductive_diagnostic=a.include_transductive_diagnostic,
    )
    payload = run_toy_pilot(cfg)
    print(render_toy_summary(payload))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        print("wrote", out)
    return 0 if payload["sanity"]["ok"] else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
PY