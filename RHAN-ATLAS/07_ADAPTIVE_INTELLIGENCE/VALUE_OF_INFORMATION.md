# Value of Information

**Status:** NORMATIVE · **Version:** 1.0

## Decision-theoretic definition

For belief `B`, action set `D`, loss `L`, candidate acquisition `a`:

```
VOI(a) = E_{o|a,B}[ min_d E_{S|o,B} L(d,S) ] - min_d E_{S|B} L(d,S) - λ_c c(a) - λ_r r(a)
```

- The first term is the expected *posterior* decision loss after the observation.
- The second is the current decision loss.
- `c(a)` is cost; `r(a)` is risk; `λ` are task weights.
- VOI can be negative; acquiring is not always good.

## Estimation

- Sample candidate observations from the world model.
- Update a *shadow* belief for each sample (no commit).
- Compute the decision loss for each.
- Report mean and interval; if the interval crosses zero, the action is `UNCERTAIN`.

## Guards

- VOI computed under `INCOMPLETE` inference is marked `LOWER_BOUND_ONLY`.
- VOI from an uncalibrated outcome model is `PROVISIONAL`.
- VOI never overrides a safety constraint.
