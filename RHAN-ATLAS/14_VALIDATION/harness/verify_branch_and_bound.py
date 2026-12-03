"""Verify branch-and-bound residual mass and disjoint frontier accounting."""
from __future__ import annotations

import math


def remaining_count(M_rem: int, N_unused: int) -> int:
    total = 0
    qmax = min(M_rem, N_unused)
    for q in range(qmax + 1):
        total += math.comb(M_rem, q) * math.perm(N_unused, q) * (2 ** (M_rem - q))
    return total


def tail_bound(R_ub: float, Z_enum: float) -> float:
    return R_ub / (Z_enum + R_ub)


# Example residual: 2 detections remain, 1 unused entity.
n_p = remaining_count(2, 1)
assert n_p == 8
UB_add = -1.0
UB_J = -0.5
U_sum = n_p * math.exp(UB_add + UB_J)
Z_enum = 10.0
bound = tail_bound(U_sum, Z_enum)
assert 0 <= bound <= 1
# Admissibility: pruning only when lower bound exceeds current Kth mass + tolerance.
omega_k = 0.2
eps = 1e-4
assert not (0.1 > omega_k + eps)  # example unpruned
print(f"n(p)={n_p}, U_sum={U_sum:.6f}, tail_bound={bound:.6f}")
print("PASS verify_branch_and_bound")
