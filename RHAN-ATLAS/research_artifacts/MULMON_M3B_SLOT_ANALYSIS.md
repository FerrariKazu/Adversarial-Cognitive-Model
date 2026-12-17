# MULMON_M3B_SLOT_ANALYSIS

## First-observation dominance

On 30 scenes with all 5 observation views permuted so each view serves as first once:

- Mean first-step state change: 44.09.
- Mean second-step state change: 13.07.
- Ratio: 3.37x.
- Query RMSE is stable across which view is first (0.0450-0.0458), indicating first-view dominance is an initialization effect, not a function of a specific view's content.

## Per-slot changes

First-step per-slot L2 changes are balanced across 7 slots (means 13-16 per slot, CV ~0.38-0.41). No slot is frozen; all slots change on every update. Permutation ambiguity remains: slot correspondence across states is not tracked beyond aggregate norms.

## Conclusion

M3-A's first-observation dominance is primarily an initialization/prior effect: the first observation moves the state far from the learned prior, regardless of which view is first. Slot-level changes are balanced. Stable semantic slot identity and feature-level causal attribution are not established.
