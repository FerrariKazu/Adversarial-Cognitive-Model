# G12 freeze proposal (2027-01-02)

**Status: proposal. Nothing is frozen and no spec file exists. It needs the owner's approval.**

## What it would freeze
| Item | Proposed |
|---|---|
| Primary metric | paired accuracy gain on all scored questions of `dev-comp-hard`, then sealed `comp-hard` once |
| Best baseline | the RHAN arm must clear the margin against **each** of B0-B4, so no baseline is picked after seeing results |
| Margin | 0.05 absolute accuracy: the smallest gain worth claiming, set as a judgement and not fitted to the toy pilot |
| Verdict | PASS if the 95% lower bound clears 0.05; FAIL if the upper bound is below it; else INCONCLUSIVE |
| Interval | scene-cluster bootstrap, paired |
| Seeds | training seeds 11, 12, 13, 14; per-scene correctness averaged over seeds before the bootstrap |
| Scene count | `max(200, ceil((2.8 * sd / 0.05)^2))`, `sd` = largest per-scene SD of the paired difference across baselines on development data (about 80% power at the 5% two-sided level) |
| Reported, not gated | attribute accuracy and relation accuracy separately |

The scene count is a rule, not a number: the SD needs per-scene results, and the pilot output files were lost. It is filled in and recorded before any comp-hard or sealed result on the gate dataset is looked at.

## What cannot be frozen yet
- **The RHAN arm.** The toy pilot compares read-outs. Its `maskpool_pred` arm is a stand-in: a mask decoder plus mask pooling. It is not the RHAN slot head or `relation_head.py` that the gate criterion names. The gate arm has to be named and built first.
- **The supervision difference.** `maskpool_pred` learns from ground-truth masks of training scenes; the dense baselines do not. Either one baseline gets the same mask signal, or the claim is limited to "with mask supervision".
- **The dataset.** The gate names Super-CLEVR (and MOVi-C for multi-view). Their terms are unread and no real-data pilot (12e) exists. A toy result cannot pass G12.

## What the toy pilot can support
It shows the toy task is learnable and that the harness health checks have something to read. The rung-80 figures the owner pasted (seeds 7-10; output files lost, rerun in progress; not re-verified) show relation accuracy of about 0.53-0.63 for the dense and k-means read-outs and about 0.89-0.99 for the mask-pooled ones. A margin chosen to fit that gap would be decided by the pilot itself, which is why the margin above is not taken from it.
