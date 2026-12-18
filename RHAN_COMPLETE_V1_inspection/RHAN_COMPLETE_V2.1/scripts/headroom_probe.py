#!/usr/bin/env python3
"""Pick the view-degradation level of the harder benchmark BEFORE any stage runs (pre-registered rule in rhan/orchestration/headroom.py).

  python scripts/headroom_probe.py --data-root /tmp/co3d_stream --weights-file <model.safetensors> --weights-sha256 <sha> --out headroom.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhan.orchestration.headroom import run_probe                       # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--categories", default="", help="comma-separated; default: the first 10 categories found")
    p.add_argument("--sequences-per-category", type=int, default=24)
    p.add_argument("--per-sequence", type=int, default=8)
    p.add_argument("--levels", default="", help="comma-separated subset of clean,mild,medium,strong")
    p.add_argument("--encoder", default="dinov2-b14")
    p.add_argument("--weights-file", default="")
    p.add_argument("--weights-sha256", default="")
    p.add_argument("--scope", default="development")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="headroom.json")
    a = p.parse_args(argv)
    cats = [c for c in a.categories.split(",") if c]
    if not cats:
        from rhan.datasets import CO3DAdapter
        cats = sorted(CO3DAdapter(a.data_root, None).categories)[:10]
    res = run_probe(a.data_root, cats, sequences_per_category=a.sequences_per_category, per_sequence=a.per_sequence,
                    levels=[x for x in a.levels.split(",") if x] or None, encoder=a.encoder, weights_file=a.weights_file,
                    weights_sha256=a.weights_sha256, scope=a.scope, device=a.device)
    Path(a.out).write_text(json.dumps(res, indent=2, sort_keys=True))
    for n, r in res["levels"].items():
        print(f"{n:8s} single {r['single_view_accuracy']:.3f}  fused({r['k_fuse']}) {r['fused_accuracy']:.3f}  gain {r['fusion_gain']:+.3f}")
    print("selection:", res["selection"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
