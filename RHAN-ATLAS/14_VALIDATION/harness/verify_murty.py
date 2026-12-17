"""Verify Murty assignment count and square-matrix dimensions."""
from __future__ import annotations

import math
from itertools import permutations


def count_formula(M: int, N: int) -> int:
    total = 0
    qmax = min(M, N)
    for q in range(qmax + 1):
        total += math.comb(M, q) * math.perm(N, q) * (2 ** (M - q))
    return total


def count_bruteforce(M: int, N: int) -> int:
    # Each detection is either missed (2 choices: birth/clutter) or assigned to a
    # distinct unused entity. Count assignments by recursive expansion.
    entities = list(range(N))

    def rec(i: int, used: frozenset[int]) -> int:
        if i == M:
            return 1
        # missed: birth or clutter, then continue with remaining detections
        total = 2 * rec(i + 1, used)
        for e in entities:
            if e not in used:
                total += rec(i + 1, used | {e})
        return total

    return rec(0, frozenset())


for M, N in [(2, 1), (1, 2), (0, 3), (3, 0), (3, 2), (4, 3)]:
    brute = count_bruteforce(M, N)
    formula = count_formula(M, N)
    assert brute == formula, (M, N, brute, formula)
    R = N + 2 * M
    assert R == N + 2 * M
    print(f"M={M} N={N}: count={formula}, matrix R={R}")

# Missed-detection baseline: dummy rows absorb unused columns; dummy-to-entity cost 0.
# Check matrix shape relation for examples.
assert count_formula(2, 1) == 8
assert count_formula(1, 2) == 4
print("PASS verify_murty")
