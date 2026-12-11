#!/usr/bin/env python3
"""G8 at scale: real small language models as the S8 controller on many DEV-eval episodes, under margins frozen in configs/prereg/g8_margins_v1.json.

  python scripts/g8_at_scale.py --run-dir /kaggle/working/rhan_runs/rhan-kaggle-v3 \\
      --model ibm-granite/granite-4.2-3b@e459acceac81e5fe67c07d9cfc72329a332e7eb1 \\
      --model HuggingFaceTB/SmolLM3-3B@<pinned commit>  --device cuda --dtype float16

Needs the run's S0-S7 DONE and Internet on (to fetch the pinned revisions).  One summary: <run>/evaluation/g8_<tag>/g8_summary.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhan.orchestration.configs import RunConfig            # noqa: E402
from rhan.orchestration.g8_scale import run_g8              # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", action="append", default=[], help="<model id>@<pinned revision>; repeat for several models")
    ap.add_argument("--stand-in", action="append", default=[], choices=["rule_based", "scripted"], help="harness check without weights")
    ap.add_argument("--tag", default="scale")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--margin-nll", type=float, default=None, help="departs from the pre-registration: the run is labelled EXPLORATORY")
    ap.add_argument("--margin-acc", type=float, default=None, help="departs from the pre-registration: the run is labelled EXPLORATORY")
    a = ap.parse_args(argv)
    models = []
    for spec in a.model:
        if "@" not in spec:
            ap.error(f"--model {spec!r}: give the pinned revision as <id>@<revision>")
        mid, rev = spec.rsplit("@", 1)
        models.append({"id": mid, "revision": rev})
    models += [{"stand_in": s} for s in a.stand_in]
    if not models:
        ap.error("give at least one --model or --stand-in")
    cfg = RunConfig.from_run_dir(a.run_dir)
    summary = run_g8(a.run_dir, cfg, models, tag=a.tag, n_episodes=a.episodes, margin_nll=a.margin_nll, margin_acc=a.margin_acc, device=a.device, dtype=a.dtype,
                     local_files_only=a.local_files_only)
    print(json.dumps({k: summary[k] for k in ("prereg", "margins_used", "exploratory", "models")}, indent=2))
    failed = sorted(m for m, r in summary["models"].items() if r.get("verdict") == "ERROR")
    if failed:
        print(f"\nERROR for {failed}: no verdict was produced (see the 'error' lines above); exit code 1", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
