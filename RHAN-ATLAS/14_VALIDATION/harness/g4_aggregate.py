"""Aggregate G4 batch reports into a single report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BATCHES = [
    "RHAN-ATLAS/14_VALIDATION/g4_batch0.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch1.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch2.json",
    "RHAN-ATLAS/14_VALIDATION/g4_batch3.json",
]


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def main():
    t1 = []
    t2 = []
    for name in BATCHES:
        report = json.loads(Path(name).read_text())
        t1.extend(report["T1"].get("raw", []))
        t2.extend(report["T2"].get("raw", []))

    def aggregate(results):
        return {
            "n_cases": len(results),
            "per_det_kl": summarize([r["per_det_kl"] for r in results]),
            "assign_kl": summarize([r["assign_kl"] for r in results]),
            "cont_error": summarize([r["cont_error"] for r in results]),
            "support_failures_total": int(sum(r["support_failures"] for r in results)),
            "support_failures_above_floor_total": int(
                sum(r["support_failures_above_floor"] for r in results)
            ),
        }

    report = {
        "T1": aggregate(t1),
        "T2": aggregate(t2),
        "batches": BATCHES,
    }
    Path("RHAN-ATLAS/14_VALIDATION/g4_flrbpf_kl_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
