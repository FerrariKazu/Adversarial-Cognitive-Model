# Critical Path

**Status:** PLANNING TARGET · **Version:** 1.0

```
Wave 0 (lock)
  → Wave 1 (contracts, hashes, ledger, audit)
    → Wave 2 (oracle, Murty/B&B, UKF, filter, checkpoint)
      → Wave 4 (factors, dependence, calibration, belief tests)
        → Wave 5 (RGB vertical slice)
          → Wave 6 (world model) ─┐
          → Wave 7 (adaptive)     ├→ Wave 11 (unified)
          → Wave 8 (memory)       │
          → Wave 10 (causal) ─────┘
```

## Longest dependency chain

`contracts → canonicalisation → assignment enumeration → particle weighting →
fixed-lag checkpoint → factor integration → vertical slice → world model →
adaptive policy → unified validation`.

## Parallelizable

- Wave 3 perception can start once Wave 1 contracts are frozen and Wave 2's
  interfaces exist; it does not need the full filter.
- Wave 8 memory can start after Wave 5; Wave 9 multimodal after Wave 5.
- ADRs and schemas are written in Wave 0–1.

## Risk

The highest-risk item is not the encoder; it is the correctness of the assignment
enumeration and the residual bound. That is why Wave 2 includes the independent
oracle before any visual integration.
