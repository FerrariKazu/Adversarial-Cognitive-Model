# G9 protocol amendment (2026-12-25)

Status: **protocol approved by the project owner before any confirmatory G9 data exists. Not yet frozen. G9 stays INCONCLUSIVE until a confirmatory run.**

## Change
| | Before | After |
|---|---|---|
| Order | planner from the first experiment | every candidate experiment once, then the planner (`coverage_first`) |
| Samples per experiment | 10 | 80 |
| Cost budget | 12 (two variables), 16 (three) | unchanged |
| Thresholds (detection >= 0.80, identification >= 0.9, calibration |z| <= 2.0) | | unchanged |

Reason: the engine could reach a confident posterior after one experiment and stop before running the one that contradicts it, and 10 samples were too few to reject a wrong space. Eight times more data per experiment is a real cost of this change.

## Exploratory result (simulation, dev seeds, not evidence)
`scripts/g9_protocol_sweep.py --runs 100 --calibration-runs 200 --n-boot 300 --samples 10 40 80`, output in `docs/g9_exploratory/heldout_sweep.json`.

| 80 samples | planner | coverage first |
|---|---|---|
| Detection, 2 design cases | 0.500 | 1.000 [0.981, 1.000] |
| Detection, 4 held-out cases | 0.233 | 0.945 [0.918, 0.963] |
| In-space false alarms | 0.002 | 0.008 [0.004, 0.019] |
| Identification rate | 0.998 | 0.992 [0.981, 0.996] |
| Calibration abs z | 0.08 [0.04, 0.14] | 0.12 [0.02, 0.20] |

Weakest case: `strong_effect_outside_fixed_delta`, 0.78, below 0.80 on its own.

## Limits
- The design cases were used to choose the protocol. The held-out cases were not, but they have now been looked at once. The protocol was not changed after looking.
- The held-out cases have the wrong noise level, not the wrong structure.
- Very small discrete causal models. Nothing here says anything about real systems.

## Proposed for the confirmatory run (needs the owner's approval)
1. Six out-of-space conditions, pooled for the verdict, each also reported alone.
2. New seed list, at least 200 worlds in-space and at least 100 per out-of-space condition.
3. No change to protocol or conditions after the first confirmatory result.

## Run config (added 2027-01-02)
The S9 config now exposes the protocol. All three are OFF by default, and the default identities do not move (run `11b15c29bc4016d4`, S9 `58cd481939b43cd6`). A test pins both.

| Field | Default | Amended protocol |
|---|---|---|
| `cee_coverage_first` | `false` | `true` |
| `cee_samples_per_experiment` | unset (10) | `80` |
| `cee_outside_cases` | `"design"` (2 cases) | `"all"` (2 design + 4 held-out = the six conditions) |

**Bug found and fixed while wiring this (2027-01-02).** `coverage_first` also reached the random, observational-only and fixed-order baselines, so the "observational only" baseline ran interventions and an S9 invariant failed. It now applies to the planner only. The exploratory numbers above ran the planner only, so they are unaffected. Under the amended protocol the planner-vs-baseline comparison is therefore between the planner with its coverage pass and unchanged baselines, on the same truths, budget and seeds.

## Still to do before freezing
Owner approval of the three points above, including the seed list and world counts.
