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
from rhan.orchestration.context import RunLayout            # noqa: E402
from rhan.orchestration.g8_scale import run_g8              # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", action="append", default=[], help="<model id>@<pinned revision>; repeat for several models")
    ap.add_argument("--stand-in", action="append", default=[], choices=["rule_based", "scripted"], help="harness check without weights")
    ap.add_argument("--tag", default="scale")
    ap.add_argument("--episodes", type=int, default=None, help="number of DEV-eval episodes (default: the pre-registered minimum)")
    ap.add_argument("--all-episodes", action="store_true", help="use every DEV-eval sequence with >= 4 views (more episodes = more power)")
    ap.add_argument("--prereg", default=None, help="pre-registration file (default: configs/prereg/g8_margins_v2.json)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--prompt-version", default="v1", choices=["v1", "v2"], help="v1 = the recorded V1 prompt; v2 states the stop contract (D-050)")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--enable-thinking", default=None, choices=["true", "false"], help="chat-template switch for thinking models (omit = not passed)")
    ap.add_argument("--stop-rule", default="model", choices=["model", "enforced"], help="model = the language model proposes stop itself (the pre-registered arm); enforced = a rule stops at ACCEPT and the model only picks views (D-300; the run is labelled EXPLORATORY)")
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
    layout = RunLayout(a.run_dir)
    required = ("S0", "S1", "S2", "S4", "S5", "S7")
    missing = [s for s in required if layout.status(s).value != "DONE"]
    if missing:
        print("G8 at scale cannot run: upstream stage(s) are not DONE:", file=sys.stderr)
        for s in missing:
            print(f"  {s}: {layout.status(s).value}", file=sys.stderr)
        print("", file=sys.stderr)
        print("Run the missing stages first, then re-run this cell.  Example:", file=sys.stderr)
        print(f"  python -m rhan.orchestration.cli train --config <config> --run-dir {a.run_dir} --stages " + ",".join(missing), file=sys.stderr)
        print("(S7 in particular must be DONE before S8/g8_at_scale; see notebook 08_active_perception.)", file=sys.stderr)
        return 2
    summary = run_g8(a.run_dir, cfg, models, tag=a.tag, n_episodes=1_000_000 if a.all_episodes else a.episodes, prereg_path=a.prereg, margin_nll=a.margin_nll, margin_acc=a.margin_acc, device=a.device, dtype=a.dtype,
                     local_files_only=a.local_files_only, prompt_version=a.prompt_version, max_new_tokens=a.max_new_tokens,
                     enable_thinking=None if a.enable_thinking is None else a.enable_thinking == "true", stop_rule=a.stop_rule)
    print(json.dumps({k: summary[k] for k in ("prereg", "prereg_frozen_in_this_run", "margins_used", "exploratory", "models")}, indent=2))
    failed = sorted(m for m, r in summary["models"].items() if r.get("verdict") == "ERROR")
    if failed:
        print(f"\nERROR for {failed}: no verdict was produced (see the 'error' lines above); exit code 1", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
