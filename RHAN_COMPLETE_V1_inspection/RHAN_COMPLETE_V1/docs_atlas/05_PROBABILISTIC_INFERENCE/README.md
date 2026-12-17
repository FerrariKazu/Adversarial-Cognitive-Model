# 05 — Probabilistic Inference

## W3 Evidence integration
Set-mode pooling E = sum(a_k * s_k) with long-only information weights (dependence can discount,
never create evidence). Exact-duplicate merging, effective-evidence count n_eff, dependence
estimation, thresholds derived on DEV. Decision protocol: ACCEPT / RETAIN / REVISE /
REQUEST_EVIDENCE / ABSTAIN with contradiction handling.

## Ledger
Append-only, hash-chained (optional per-entry HMAC + external anchor). Admits only OBSERVED records.
Refuses records whose mask source is the ground-truth oracle (LeakageError).

## Guarantees
Belief is a pure function of the ledger; result invariant to record order; permutation invariance;
exact-duplicate invariance; no confidence inflation under duplicates.

## Gates
G4 (paired NLL vs baseline), G5 (belief revision, contradiction, abstention).
