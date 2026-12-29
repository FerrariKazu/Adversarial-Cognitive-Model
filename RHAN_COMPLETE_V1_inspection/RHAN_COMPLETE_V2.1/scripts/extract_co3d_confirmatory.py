#!/usr/bin/env python3
"""Plan and record a confirmatory CO3D extraction run without running any evaluation.

  python scripts/extract_co3d_confirmatory.py --config docs/step5/confirmatory_co3d.yaml --out runs/confirmatory_co3d/plan.json

This writes a resumable manifest/plan only. It does not extract features, train, or evaluate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def _load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    # Minimal fallback for the simple key/value + list layout used here.
    out = {}
    key = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- "):
            out.setdefault(key, []).append(s[2:].strip())
            continue
        if ":" in s:
            k, v = s.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v == "":
                key = k
                out[k] = []
                continue
            key = k
            if v.lower() in ("true", "false"):
                out[k] = v.lower() == "true"
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="docs/step5/confirmatory_co3d.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    cfg = _load_config(Path(a.config))
    planned = int(cfg["planned_sequence_clusters"])
    minimum = int(cfg["minimum_sequence_clusters"])
    if planned < minimum:
        raise SystemExit("planned_sequence_clusters must be >= minimum_sequence_clusters")
    plan = {
        "run_identity": cfg["run_identity"],
        "categories": list(cfg["categories"]),
        "planned_sequence_clusters": planned,
        "minimum_sequence_clusters": minimum,
        "frames_per_sequence": int(cfg.get("frames_per_sequence", 8)),
        "resumable": bool(cfg.get("resumable", True)),
        "split_seed": int(cfg.get("split_seed", 0)),
        "sealed_fraction": float(cfg.get("sealed_fraction", 0.3)),
        "counts_as_evidence": False,
        "evaluation_run": False,
    }
    manifest = json.dumps(plan, sort_keys=True)
    plan["plan_sha256"] = hashlib.sha256(manifest.encode()).hexdigest()
    out = Path(a.out) if a.out else Path(cfg.get("manifest", "runs/confirmatory_co3d/plan.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out), "run_identity": plan["run_identity"],
                      "planned_sequence_clusters": planned, "minimum_sequence_clusters": minimum}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY