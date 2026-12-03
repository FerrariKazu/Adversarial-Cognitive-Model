# Runtime Profiles

**Status:** PLANNING TARGET · **Version:** 1.0

## Local development (initial vertical slice)

| Resource | Target |
|---|---|
| GPU | optional; encoder may run CPU |
| Particles | 512 |
| Max entities | 8 |
| Lag | 30 epochs / 2 s |
| Assignment cap | 64 hypotheses per particle (configurable) |
| Computation refinements | ≤3 per epoch |
| Active requests | ≤2 per episode |
| Storage | local JSON + npz + SQLite audit index |
| Expected latency | measured, not asserted; log p50/p95 |

## Research deployment

2048 particles, 32 entities, multi-GPU encoder, 10k assignment hypotheses,
object storage for audit, Postgres for memory metadata. All numbers are planning
targets until measured.

## Long-term deployment

Multiple sensors, multimodal encoders, multi-view Gaussian clusters, distributed
inference, long-running memory, append-only audit with retention policy.

## Failure policy

Resource exhaustion must produce `inference_status = INCOMPLETE` with a reason and
the unmet mathematical bound. It must never silently reduce particle count,
truncate assignments without a bound, or skip a factor.
