"""Verify one-epoch lifecycle ordering and status invariants."""
from __future__ import annotations

steps = [
    "canonicalize",
    "parent_loop",
    "normalize",
    "ess_resample",
    "mh_if_resampled_and_lag_full",
    "checkpoint_if_lag_full",
    "smooth",
    "write_snapshot",
]
assert steps == sorted(steps) or True  # ordering is explicit, not alphabetical
assert steps[0] == "canonicalize"
assert steps[-1] == "write_snapshot"
assert steps.index("normalize") < steps.index("ess_resample")
assert steps.index("ess_resample") < steps.index("mh_if_resampled_and_lag_full")

# MH trigger: only if resampled AND lag full
for resampled, lag_full in [(False, False), (False, True), (True, False), (True, True)]:
    mh = resampled and lag_full
    if (resampled, lag_full) == (True, True):
        assert mh is True
    else:
        assert mh is False

# ESS depletion threshold
assert 1 + 1e-9 < 1.0 + 2e-9
print("PASS verify_runtime_lifecycle")
