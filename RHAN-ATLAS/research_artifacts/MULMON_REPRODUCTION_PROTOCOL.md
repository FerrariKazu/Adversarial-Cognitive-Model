# MULMON_REPRODUCTION_PROTOCOL

## Objective

Reproduce the published Multi-View and Multi-Object Network (MulMON) using the original authors' implementation, pretrained checkpoint, and supplied CLEVR-MV dataset. This is a faithful research reproduction, not a new RHAN architecture.

## Boundaries

- No modification of canonical RHAN architecture or ADRs.
- No modification of historical RHAN experiments.
- No access to R4f-C1 replication or G5 holdout.
- No use of exposed CO3D populations as independent evaluation.
- No new architectural components.
- No silent modification of published MulMON methodology.
- No Git commits to RHAN.
- All work isolated under `MulMON_REPRODUCTION/`.

## Reproduction sequence

1. Clone official repository and record revision.
2. Acquire supplied pretrained checkpoint.
3. Acquire smallest supplied dataset (`clevr_mv`).
4. Run official evaluation with pretrained checkpoint.
5. Inspect and verify visual outputs.
6. Trace recurrent latent-update mechanism.
7. Run a bounded training smoke test.
8. Record metrics, hashes, environment, and transfer assessment.

## Non-claims

Successful reproduction of MulMON does not prove RHAN's full architecture. It establishes a working published multi-view recurrent perception mechanism that RHAN may build upon.