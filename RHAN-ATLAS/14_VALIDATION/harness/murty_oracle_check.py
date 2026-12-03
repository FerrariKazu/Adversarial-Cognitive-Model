#!/usr/bin/env python3
"""Compare production Murty enumeration with the independent oracle.

Run from any directory:

    python3 RHAN-ATLAS/14_VALIDATION/harness/murty_oracle_check.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rhan_atlas.inference import enumerate_murty  # noqa: E402
from rhan_atlas.verification.oracle import oracle  # noqa: E402


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def compare(problem: dict) -> None:
    reference = oracle(problem)
    result = enumerate_murty(problem, assignment_cap=1_000_000, tail_tolerance=1e-12)
    assert result.exhaustive and result.complete
    assert result.n_max == reference["n_max"]
    assert result.n_assignments_possible == reference["n_assignments"]
    got = {assignment.choices: assignment.log_weight for assignment in result.assignments}
    expected = {
        tuple(tuple(choice) for choice in assignment["choices"]): assignment["log_weight"]
        for assignment in reference["assignments"]
    }
    assert got.keys() == expected.keys()
    for choices, log_weight in expected.items():
        assert close(got[choices], log_weight), (choices, got[choices], log_weight)
    assert close(result.log_partition, reference["log_partition"])


def main() -> None:
    rng = random.Random(20261126)
    checked = 0
    for m in range(0, 5):
        for n in range(0, 4):
            for trial in range(3):
                problem = {
                    "n_entities": n,
                    "n_detections": m,
                    "association_log_masses": [
                        [rng.uniform(-2.0, 1.0) for _ in range(n)] for _ in range(m)
                    ],
                    "birth_log_masses": [rng.uniform(-2.0, 1.0) for _ in range(m)],
                    "clutter_log_masses": [rng.uniform(-2.0, 1.0) for _ in range(m)],
                }
                compare(problem)
                checked += 1
    print(f"PASS murty_oracle_check: {checked} problems, tolerance 1e-10")


if __name__ == "__main__":
    main()
