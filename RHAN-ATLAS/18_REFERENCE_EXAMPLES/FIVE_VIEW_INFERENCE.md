# Five-View Inference Reference Example

**Status:** ILLUSTRATION (not experimental evidence) · **Version:** 1.0

This example exercises the full inference contract. Numbers are chosen to make the
arithmetic explicit; they are not measurements.

## Setup

Binary proposition `H`: "the tracked object is the target category". Prior
`P(H=1)=P(H=0)=0.5` (odds 1.0).

Five observations:
- `C1`,`C2`: same acquisition session (shared source). They must enter as one joint
  group, not two independent factors.
- `C3`: degraded but informative.
- `C4`: partially occluded and contradictory.
- `C5`: identity uncertain; two assignment hypotheses `a1` (belongs to target) and
  `a2` (belongs to a distractor).

## Likelihoods (illustrative)

| Evidence | `p(E|H=1)` | `p(E|H=0)` | LR |
|---|---:|---:|---:|
| `(C1,C2)` joint | 0.30 | 0.10 | 3.00 |
| `C3` | 0.70 | 0.40 | 1.75 |
| `C4` | 0.20 | 0.50 | 0.40 |

The joint group LR is 3.00. Multiplying the two views as independent would give
`3×3=9`, an overcount; the blueprint forbids it.

## Fifth-view marginalization (corrected)

```
Λ5 = [Σ_a P(a|G5,H) p(C5|H,a,G5)] / [Σ_a P(a|G5,¬H) p(C5|¬H,a,G5)]
```

Assume:
`P(a1|H)=0.8`, `P(a2|H)=0.2`, `p(C5|H,a1)=0.9`, `p(C5|H,a2)=0.2`;
`P(a1|¬H)=0.4`, `P(a2|¬H)=0.6`, `p(C5|¬H,a1)=0.3`, `p(C5|¬H,a2)=0.7`.

```
numerator   = 0.8·0.9 + 0.2·0.2 = 0.76
denominator = 0.4·0.3 + 0.6·0.7 = 0.54
Λ5 = 0.76 / 0.54 = 1.4074
```

A simplified calculation that fixes `a1` and treats `C5` as certainly on-target
would give a larger factor; the value 2.2 quoted in earlier discussion is valid
only under its explicit fixed-assignment assumptions. It is not the general value.

## Posterior

```
posterior odds = 1.0 × 3.00 × 1.75 × 0.40 × 1.4074 = 2.9555
P(H=1|E) = 2.9555 / (1 + 2.9555) = 0.7472
```

## Conflict retention

`C4` opposes `C1,C2` and `C3`. A `ConflictRecord` is retained with severity equal
to the Jensen–Shannon distance between the normalized factor vectors. The
posterior is not forced to 1.0 by dropping `C4`.

## Acquisition vs computation

- A new view would be a **sensing** action with a new `acquisition_id`.
- Re-cropping `C4` at higher resolution would be a **computation** action that
  replaces the `C4` factor with a `supersedes` link; it is not a new witness.

Illustrative values (not measured): `VOI(sense)=0.05`, `VOC(compute)=0.03`,
costs equal. Choose sensing, subject to the budget of two requests.

## Abstention

If `C4` conflict severity exceeds the task threshold and the sensing budget is
exhausted, the decision is `ABSTAIN` with `evidence_sufficiency=INSUFFICIENT` and
an escalation naming the unresolved proposition.

## What the example proves and does not prove

It proves the arithmetic and the separation of joint likelihood, assignment
marginalization, conflict, and action types. It does not prove that the model is
correct on real data.
