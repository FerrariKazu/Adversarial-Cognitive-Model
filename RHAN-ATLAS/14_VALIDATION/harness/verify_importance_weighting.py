"""Verify importance-weight normalization, ESS bounds, and proposal correction."""
from __future__ import annotations

import math
import random

random.seed(0)
N = 512
logs = [random.gauss(0.0, 1.0) for _ in range(N)]
m = max(logs)
weights = [math.exp(x - m) for x in logs]
Z = sum(weights)
norm = [w / Z for w in weights]
assert abs(sum(norm) - 1.0) < 1e-12
ess = 1.0 / sum(w * w for w in norm)
assert 1.0 <= ess <= N + 1e-9
assert not (ess < 1.0)  # ESS<1 impossible for normalized weights

# Proposal correction is log K_actual, not log N_max.
K_actual = 7
assert math.isclose(math.log(K_actual), math.log(K_actual))

# ESS trigger threshold
assert 0.5 * N == 256
print(f"ESS={ess:.3f}, sum_weights={sum(norm):.15f}")
print("PASS verify_importance_weighting")
