#!/usr/bin/env python3
"""Verify branch-and-bound enumeration, disjoint frontier, and residual mass.

Run from any directory:

    python3 RHAN-ATLAS/14_VALIDATION/harness/bb_residual_check.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rhan_atlas.inference import JointFactor, enumerate_branch_and_bound  # noqa: E402
from rhan_atlas.verification.oracle import oracle  # noqa: E402


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def joint(context: dict) -> float:
    choices = context["choices"]
    if not choices:
        return 0.0
    if choices[0][0] == "E":
        return 0.5
    if choices[0][0] == "B":
        return -0.25
    return 0.0


def reference(problem: dict) -> dict:
    return oracle(
        {
            **{key: value for key, value in problem.items() if key != "joint_factors"},
            "joint_factors": [joint],
        }
    )


def frontier_is_disjoint(nodes: list[dict]) -> bool:
    fixed_sets = []
    for node in nodes:
        fixed = {}
        for item in node["fixed"]:
            detection = item["detection"]
            choice = tuple(item["choice"])
            if detection in fixed and fixed[detection] != choice:
                return False
            fixed[detection] = choice
        fixed_sets.append(fixed)
    for i, left in enumerate(fixed_sets):
        for right in fixed_sets[i + 1 :]:
            shared = set(left) & set(right)
            # Different fixed choices prove disjoint branches.  If every shared
            # decision agrees, one node is an ancestor/duplicate of the other
            # and the frontier overlaps.
            if all(left[detection] == right[detection] for detection in shared):
                if left.keys() <= right.keys() or right.keys() <= left.keys():
                    return False
    return True


def main() -> None:
    rng = random.Random(20261127)
    exhaustive_checked = 0
    bounded_checked = 0
    for n in range(0, 4):
        for m in range(0, 5):
            for trial in range(3):
                problem = {
                    "n_entities": n,
                    "n_detections": m,
                    "association_log_masses": [
                        [rng.uniform(-2.0, 1.0) for _ in range(n)] for _ in range(m)
                    ],
                    "birth_log_masses": [rng.uniform(-2.0, 1.0) for _ in range(m)],
                    "clutter_log_masses": [rng.uniform(-2.0, 1.0) for _ in range(m)],
                    "joint_factors": [
                        JointFactor("joint", joint, max_log_mass=0.5)
                    ],
                }
                ref = reference(problem)
                full = enumerate_branch_and_bound(
                    problem, assignment_cap=1_000_000, tail_tolerance=1e-12
                )
                assert full.exhaustive and full.complete
                assert full.n_max == ref["n_max"]
                assert full.n_assignments_possible == ref["n_assignments"]
                got = {assignment.choices: assignment.log_weight for assignment in full.assignments}
                expected = {
                    tuple(tuple(choice) for choice in assignment["choices"]): assignment["log_weight"]
                    for assignment in ref["assignments"]
                }
                assert got.keys() == expected.keys()
                for choices, log_weight in expected.items():
                    assert close(got[choices], log_weight)
                assert close(full.log_partition, ref["log_partition"])
                assert not full.frontier_nodes
                assert frontier_is_disjoint(list(full.frontier_nodes))
                exhaustive_checked += 1

                if ref["n_assignments"] > 1:
                    cap = rng.randint(1, ref["n_assignments"] - 1)
                    bounded = enumerate_branch_and_bound(
                        problem,
                        assignment_cap=cap,
                        tail_tolerance=1e-12,
                    )
                    assert frontier_is_disjoint(list(bounded.frontier_nodes))
                    total = math.exp(ref["log_partition"])
                    retained = math.fsum(
                        math.exp(log_weight) for log_weight in bounded.log_weights
                    )
                    omitted = total - retained
                    assert bounded.residual_mass_bound is not None
                    assert bounded.residual_mass_bound + 1e-9 >= omitted
                    assert bounded.tail_bound is not None
                    assert bounded.tail_bound + 1e-9 >= omitted / total
                    best = sorted(
                        (assignment["log_weight"] for assignment in ref["assignments"]),
                        reverse=True,
                    )[:cap]
                    got_top = sorted(bounded.log_weights, reverse=True)
                    assert all(close(a, b) for a, b in zip(got_top, best))
                    bounded_checked += 1

    print(
        "PASS bb_residual_check: "
        f"{exhaustive_checked} exhaustive, {bounded_checked} bounded, tolerance 1e-10"
    )


if __name__ == "__main__":
    main()
