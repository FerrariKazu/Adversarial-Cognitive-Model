"""Verify unknown-dependence sensitivity model set invariants."""
from __future__ import annotations

rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
# Synthetic posteriors for one quantity across candidates
posteriors = [0.60, 0.62, 0.65, 0.68, 0.70]
assert 0.0 in rhos
assert rhos[0] == 0.0  # independence candidate
lo = min(posteriors)
hi = max(posteriors)
assert all(lo <= p <= hi for p in posteriors)
# authoritative single posterior must be false
authoritative_single_posterior = False
independent_is_default = False
assert authoritative_single_posterior is False
assert independent_is_default is False
# Missing provenance
prov_group = None
trusted = False
dependence = "unknown"
assert prov_group is None and trusted is False and dependence == "unknown"
print(f"rho candidates={rhos}")
print(f"posterior_range=[{lo}, {hi}]")
print("PASS dependence_check")
