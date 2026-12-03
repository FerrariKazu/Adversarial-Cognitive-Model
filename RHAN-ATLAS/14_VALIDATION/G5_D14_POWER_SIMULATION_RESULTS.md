# G5 D-14 Power Simulation — Planning Results (DRAFT, NOT APPROVED)

Monte Carlo reproduction of the S-09 category-stratified paired bootstrap gate.
Planning only: no confirmatory data, no freeze, no audit. DE = 1.0 throughout (see note).

## 1. Bootstrap power by alternative effect and variance

| Δ_true | σ | n (total) | power (bootstrap) | 95% MC CI | normal-approx power | SE (normal) |
|---|---:|---:|---:|---|---:|---:|
| +0.12 | 0.20 | 316 | 0.557 | [0.509, 0.605] | 0.489 | 0.0124 |
| +0.12 | 0.30 | 316 | 0.287 | [0.245, 0.334] | 0.286 | 0.0185 |
| +0.12 | 0.40 | 316 | 0.198 | [0.161, 0.239] | 0.202 | 0.0247 |
| +0.15 | 0.20 | 316 | 1.000 | [0.990, 1.000] | 0.992 | 0.0124 |
| +0.15 | 0.30 | 316 | 0.870 | [0.833, 0.899] | 0.854 | 0.0185 |
| +0.15 | 0.40 | 316 | 0.675 | [0.628, 0.719] | 0.647 | 0.0247 |
| +0.20 | 0.20 | 316 | 1.000 | [0.990, 1.000] | 1.000 | 0.0124 |
| +0.20 | 0.30 | 316 | 1.000 | [0.990, 1.000] | 1.000 | 0.0185 |
| +0.20 | 0.40 | 316 | 0.998 | [0.986, 1.000] | 0.992 | 0.0247 |

Reading: the normal approximation and the bootstrap agree within Monte Carlo noise for these designs; neither is treated as an upper bound on the other. The bootstrap is the actual gate (S-09); the normal approximation is planning convenience only.

## 2. Sensitivity to audit loss and a single bowl exclusion

| Design | total n | σ=0.30 power (bootstrap) | MC CI |
|---|---:|---:|---|
| metadata pool (floor≥3) | 316 | 0.858 | [0.820, 0.888] |
| bowl loses 1 sequence | 315 | 0.833 | [0.793, 0.866] |
| ~10% proportional audit loss | 284 | 0.815 | [0.774, 0.850] |

## 3. Minimum per-category n for meaningful bootstrap uncertainty

| n per category | median distinct replicates | min distinct | fraction zero variance | median LCB (Δ=+0.20) | power (Δ=+0.20) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1.000 | 0.189 | 0.810 |
| 2 | 199 | 196 | 0.000 | 0.132 | 0.650 |
| 3 | 200 | 200 | 0.000 | 0.132 | 0.653 |
| 4 | 200 | 200 | 0.000 | 0.131 | 0.740 |
| 5 | 200 | 200 | 0.000 | 0.141 | 0.823 |
| 6 | 200 | 200 | 0.000 | 0.144 | 0.827 |
| 8 | 200 | 200 | 0.000 | 0.152 | 0.947 |
| 10 | 200 | 200 | 0.000 | 0.152 | 0.950 |

n=1 gives a single replicate value and zero variance: no uncertainty estimate at all, so a confidence bound is meaningless. n=2 retains only a handful of distinct replicate values per dataset. From n=3 upward the bootstrap has enough support to estimate uncertainty; n=4 is where the distinct-replicate count becomes comfortably large. This is a property of the bootstrap, not a feasibility rescue: bowl's 10 (floor≥3) or 9 (floor≥6) sequences are well above it.

## 4. Notes

- DE is fixed at 1.0. Category stratification is the design and is handled by the two-stage estimator; it is not clustering. No defensible within-category dependence model exists, so inventing a DE > 1 would be a tuning decision, not a measurement.
- The normal approximation is not claimed to be an upper bound; the simulation compares the two and they agree within Monte Carlo noise here.
- Power is reported for Δ_true = +0.12, +0.15, +0.20 as separate scenarios. The alternative effect is an owner-frozen assumption; it is not selected from these results.
- Bowl treatment: if the near-duplicate audit excludes one or more bowl sequences and bowl falls below the defensible minimum, the stop condition (OD-D14-6) applies: report the achievable MDE or obtain a separately authorised source (uCO3D under D-11). No category is dropped, no threshold is relaxed, and no many-view sequence is admitted.
