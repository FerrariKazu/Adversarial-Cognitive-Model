# G5 ΔBrier Definition and Dependence on Temperature

**Status:** DOCUMENTATION (non-normative until frozen preregistration). Owner request 2026-12-05.
**Scope:** Secondary endpoint S-08 (Brier acceptance, two-sided).

## Definition

```
ΔBrier = mean_per_sequence(Brier_RHAN) − mean_per_sequence(Brier_prior)
```

- `Brier_RHAN` for a sequence = mean over that sequence's frames/queries of `(p_RHAN − y)^2`,
  where `p_RHAN = sigmoid(logit_RHAN / T)` is the **calibrated** RHAN detection score.
- `Brier_prior` for a sequence = mean over the same frames/queries of `(p_prior − y)^2`,
  where `p_prior` is the prior-only baseline's (uncalibrated) score.
- The two arrays must be aligned per sequence (paired). The decision uses the paired
  sequence-level bootstrap (`brier_improvement` in `rhan_atlas/evaluation/acceptance.py`):
  - `rule="two_sided"` (frozen S-08): pass iff the two-sided `(1−α)` interval for
    `ΔBrier` lies entirely below 0 (i.e. `upper < 0`).
  - `rule="one_sided"`: pass iff the one-sided `(1−α)` upper bound is below 0.
- Negative `ΔBrier` means RHAN is better (lower Brier) than the prior-only reference.

## Dependence on temperature T

- `Brier_prior` does **not** depend on T (the prior-only baseline is not calibrated by T).
- `Brier_RHAN` depends on T **directly**: `p_RHAN = sigmoid(logit_RHAN / T)`. Changing T
  rescales every RHAN confidence, which changes every squared error `(p − y)^2`.
- Therefore `ΔBrier` is a function of the chosen calibration interpretation (A vs B),
  and the gate outcome is **not** invariant to T (unlike AP50, which the float-ties check
  showed is invariant under T ∈ {1, 0.44, 10, 68}).

## Measured values (calibration sequences, 20 seq / 80 frames)

| Interpretation | T | Brier_RHAN (before T) | Brier_RHAN (after T) | ΔBrier (vs prior) |
|---|---|---|---|---|
| A (per-query IoU≥0.5) | ~10.083 | 0.3576 | 0.2476 | depends on prior Brier (not in this artifact) |
| B (one-to-one matching) | ~0.4386 | 0.0243 | 0.01238 | depends on prior Brier (not in this artifact) |

Both interpretations lower Brier_RHAN after calibration. Interpretation B yields the lower
absolute Brier (0.01238) because its positive rate is low (0.0127) and T<1 sharpens
confidence toward the rare positive class.

## Owner decision (2026-12-05)

- Interpretation B chosen for the calibration artifact (frozen:
  `G5_CALIBRATION_ARTIFACT_FROZEN.json`, T=0.4385987576976335).
- ECE/Brier gates (S-07, S-08) remain as written; calibration is **gating for the
  calibration secondary endpoints** and non-gating for the AP50 primary.
- The ΔBrier gate must be evaluated under the frozen T (interp B). It cannot be
  evaluated on the pilot alone because the prior-only per-sequence Brier is not yet
  computed on the confirmatory population.
- 65-positive limitation: interp B calibration rests on 65 positives across 20 sequences;
  state this caveat in the preregistration.

## Provenance

- `rhan_atlas/evaluation/acceptance.py::brier_improvement` (implementation).
- `RHAN-ATLAS/14_VALIDATION/G5_EVALUATION_CONTRACT_V2_NORMATIVE.md` §S-08.
- `RHAN-ATLAS/14_VALIDATION/G5_CALIBRATION_ARTIFACT_FROZEN.json` (frozen T).
PY