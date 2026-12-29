#!/usr/bin/env python3
"""Which training recipe learns relations on every seed? Control arm (maskpool_gt), rung-80 only.

Dev tuning, never evidence. Safe to stop and rerun: finished runs are skipped.

  python scripts/g12_recipe_sweep.py --weights-file W --out-dir DIR
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

RECIPES = {"baseline": [], "warmup": ["--relation-warmup", "0.25"], "flat": ["--lr-schedule", "flat"],
           "warmup_flat": ["--relation-warmup", "0.25", "--lr-schedule", "flat"]}


def result(path: Path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if data.get("complete") else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="7,8,9,10")
    ap.add_argument("--recipes", default=",".join(RECIPES))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    digest = hashlib.sha256()
    with open(a.weights_file, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds, names = a.seeds.split(","), a.recipes.split(",")
    script = str(Path(__file__).with_name("g12_readout_pilot.py"))
    for seed in seeds:
        for name in names:
            out = out_dir / f"{name}_seed{seed}.json"
            if result(out) is None:
                print(f"=== {name} seed {seed}", flush=True)
                subprocess.run([sys.executable, script, "--backbone", "dinov2", "--weights-file", a.weights_file,
                                "--weights-sha256", digest.hexdigest(), "--device", a.device, "--seed", seed,
                                "--arms", "maskpool_gt", "--rungs", "80", "--out", str(out), *RECIPES[name]])
    print("\nrecipe        seed  attribute  relation  best_step")
    for name in names:
        for seed in seeds:
            data = result(out_dir / f"{name}_seed{seed}.json")
            if data is None:
                print(f"{name:<13} {seed:>4}  not finished")
                continue
            arm = data["rungs"][0]["arms"]["maskpool_gt"]
            m = arm["metrics"]["dev-in"]
            print(f"{name:<13} {seed:>4}  {m['attribute']['accuracy']:9.3f}  {m['relation']['accuracy']:8.3f}"
                  f"  {arm['training']['best_step']:9d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
