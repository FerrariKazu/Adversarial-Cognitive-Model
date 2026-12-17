# 15 — Implementation Roadmap

## Stages S0–S9
| Stage | Subsystem | Requires | Trains | Supplies evidence for |
|---|---|---|---|---|
| S0 | W0 data, frozen-encoder features, splits, audit | — | no | G0, G1 |
| S1 | W0 semantic head (Stage-1B-style per-view logits) | S0 | yes | G1 |
| S2 | W1 mask head, pooling arms, object head | S0 | yes | G2 |
| S3 | W2 calibration, ensemble, error predictor, shift, selective risk | S0, logits stage | yes | G3 |
| S4 | W3 integration, dependence, belief revision, thresholds | S0, logits stage, S3 | no | G4, G5 |
| S5 | W4 passive world model | S0 (and S2) | yes | G6 |
| S6 | W4 action-conditioned world model (simulator only) | — | yes | G6 |
| S7 | W5 equal-conditions policy comparison | S0, S1/S2, S4, S5 (and S6) | no | G7 |
| S8 | W6 controller harness (scripted stand-ins, fault injection) | S0,S1,S2,S4,S5,S7 | no | G8 |
| S9 | W7 causal engine and integrated system | all earlier | no | G9, G10 |

## S10 (V2 extension)
Open-set rejection of unseen parts (G11). Thresholds proposed, unapproved.

## Stage status
PENDING, RUNNING, PAUSED, DONE, FAILED, BLOCKED, STALE.

## Blockers
A stage that cannot run for a fact about inputs returns BLOCKED with reason and exit code 2.
