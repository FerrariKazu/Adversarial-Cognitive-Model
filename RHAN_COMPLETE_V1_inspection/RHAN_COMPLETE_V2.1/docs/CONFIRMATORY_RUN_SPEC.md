# Confirmatory run specification for G2, G4 and G9 (DRAFT 0.1, 2026-12-24)

Status: **sizing and decision rules, written before any new data is looked at. No threshold changes.** The thresholds stay exactly those of `preregistered:gate_thresholds_v2` (G2 accuracy gain >= 0.02, G4 NLL difference <= -0.01, G9 criteria as frozen). Everything below is dev scope with `counts_as_evidence = False` until a confirmatory run is frozen and its sealed partition is opened once. The sealed TEST partition is not touched by anything in this document.

## 0. How sizes were derived

All numbers come from the current dev run (`rhan-kaggle-v4-medium-s29-g10`, gate reports `gates/G2.json`, `G4.json`, `G9.json`). For a mean difference estimated over `n` independent clusters, the 95% half-width is `1.96 * sigma / sqrt(n)`. The per-cluster SD `sigma` is back-solved from the reported interval: `SE = half-width / 1.96`, `sigma = SE * sqrt(n)`. These are planning approximations (normal theory on a cluster bootstrap), not guarantees. The rule applied by the gates is unchanged: >= criteria use the lower bound, <= criteria use the upper bound.

| Gate | Estimate [95% CI] now | n clusters now | Threshold | Back-solved sigma |
|---|---|---|---|---|
| G2 accuracy gain | 0.0146 [0.0068, 0.0226] | 540 | >= 0.02 | 0.0936 |
| G4 NLL vs best conventional baseline | -0.01545 [-0.06628, +0.02491] | 306 | <= -0.01 | 0.4076 |
| G9 out-of-space detection rate | 0.275 [0.161, 0.428] | 40 | >= 0.80 | Bernoulli, 0.447 |
| G9 calibration_abs_z | 0.224 [0.198, 2.269] | 196 | <= 2.0 | not normal (see 3) |

## 1. G2 (accuracy gain of predicted masks over the baseline, needs >= 0.02)

The current point estimate (0.0146) is **below** the threshold. More clusters narrow the interval but do not move the estimate. If the true gain is 0.0146:

- to make the upper bound fall below 0.02 (a clean FAIL) needs about 1,160 clusters;
- to PASS the gate the lower bound must reach 0.02, which is impossible if the true gain is 0.0146 at any n. A PASS needs a true gain above 0.02 plus margin: at 2,360 clusters (80% power) the detectable true gain is about 0.02 + 2.8 * 0.0936/sqrt(2360) = 0.0254.

**Plan.** Target at least 2,400 independent sequence clusters, drawn from more CO3D categories than the current run, with a new split plan, a new feature extraction run and a new run identity (the existing run identity hash is not reused). Clusters are whole sequences (`group_id`), never frames. Minimum acceptable: 1,200. The sealed partition is reserved by hash before extraction (same mechanism as `rhan.compositional.splits`).

**Pre-declared reading.** At >= 1,200 clusters: lower bound >= 0.02 -> PASS; upper bound < 0.02 -> FAIL; otherwise INCONCLUSIVE. We expect FAIL or INCONCLUSIVE if the effect stays near 0.015, and we say so in advance.

## 2. G4 (NLL difference against the best conventional baseline, needs <= -0.01)

The estimate (-0.0155) clears the threshold, but sigma is large (0.41 per cluster). The interval is tied to `n`:

| clusters | half-width |
|---|---|
| 306 (now) | 0.046 |
| 1,000 | 0.025 |
| 2,400 | 0.016 |

- To make the upper bound <= -0.01 when the true effect is -0.0155 needs about 21,500 clusters (50% power) or 43,800 (80% power). **This is infeasible with CO3D-sized data.**
- At 2,400 clusters the true effect must be about -0.033 or better for 80% power; about -0.026 for 50%.

**Plan.** Do not spend a confirmatory data run to resolve G4. Report G4 as **power-limited**: "the point estimate favours the method by 0.0155 nats, the interval at the largest feasible n still contains values above the threshold". If a more sensitive design is wanted, change what is measured (a paired, lower-variance statistic such as per-point NLL difference averaged within clusters, or a stronger baseline/ablation pair), pre-register it as a new criterion, and do not retrofit the threshold. A larger G2 run (section 1) is evaluated on G4 for free at its larger n and is reported, but is not used to claim a pass.

## 3. G9 (open-set identification and calibration)

- **identification_rate** 0.983 [0.941, 0.995] over 120 clusters vs >= 0.9: already met; keep >= 200 clusters.
- **calibration_abs_z** 0.224 [0.198, 2.269]: the interval is very asymmetric (a heavy tail of a few clusters), so the normal-theory sizing does not apply. Recompute from `gates/G9.json` per-cluster values before launch and size by bootstrap on the actual per-cluster vector; do not tune the threshold.
- **out_of_space_detection_rate** 0.275 [0.161, 0.428] over 40 clusters vs >= 0.80 under the old protocol.

**Correction (2026-12-25).** An earlier draft called this a detector problem and expected a FAIL. That was wrong: it is the experiment protocol (order and sample size). See `G9_PROTOCOL_AMENDMENT.md`; the threshold is unchanged.

**Plan.** Simulate at least 200 worlds (CPU only, cheap), at least 100 per out-of-space condition, with a new seed list recorded in the freeze record, under the amended protocol.

## 4. Order and stopping rules

1. Freeze this spec (derivation id, sizes, seeds, split-plan hash, sealed hash) before extraction.
2. Run G9 on simulated worlds first (cheap), then the CO3D extension for G2.
3. Verdicts are read only through `rhan validate --specs`, conservative bound, with the cluster counts above. No re-run with different seeds after seeing a verdict; a re-run needs a new identity and counts as a new exploratory run.
4. Whatever the outcome, record it in `SCIENTIFIC_GATES.md` as dev-derived until the sealed look.
5. No GPU-hour estimate is given here; measure on the first shard.

## 5. What this spec does not claim

- It does not claim any gate will pass.
- It does not change a threshold, a spec or the default run identity.
- G4 and the out-of-space part of G9 are expected not to PASS from more data of this kind; the spec says so in advance so that a later FAIL or INCONCLUSIVE is not presented as a surprise.
