# Property Tests

**Status:** NORMATIVE · **Version:** 1.0

| ID | Property | Setup | Procedure | Expected | Threshold |
|---|---|---|---|---|---|
| P-01 | Exact duplicate invariance | 5 observations, one copied | Insert copy with new filename/id | Factor set and posterior unchanged | bitwise identical |
| P-02 | Duplicate across sessions | same pixels, same acquisition id | Re-ingest in a new session | One canonical witness | invariant |
| P-03 | Independent capture same pixels | same pixels, different acquisition id | Add observation | Two records, dependence unknown, sensitivity band | band reported |
| P-04 | Order invariance | permute 8 factors | Apply in all permutations | Categorical posterior same; covariance same; support/truncation same | 1e-6 / 1e-4 |
| P-05 | Certified neutral | factor with valid certificate | Apply | Log-weight change exactly 0 | 0.0 |
| P-06 | Invalid certificate | expired/mismatched cert | Apply | Factor used with stated likelihood; status flags invalid cert | no silent neutral |
| P-07 | Assignment validity | 3 entities, 3 detections | Enumerate | Every assignment uses each entity ≤1; births/clutter private | 100% |
| P-08 | Murty/oracle agreement | small matrices | Compare | Same assignments and weights | 1e-10 |
| P-09 | Residual bound | K sweep | Compute ε_tail | Monotone non-increasing; ≤ bound | exact |
| P-10 | Coalescence restriction | near-identical particles | Attempt merge | Refused unless all canonical fields equal | exact |
| P-11 | Checkpoint no double count | apply factors, checkpoint, restore | Replay | Posterior identical; no factor applied twice | bitwise |
| P-12 | Boundary semantics | lag advance | Compare checkpoint to filtering posterior | Equal; not smoothed | 1e-9 |
| P-13 | Serialization round-trip | all records | Write/read | Equal canonical bytes | bitwise |
| P-14 | Bounded memory | N=512, cap=64 | Run 100 epochs | Memory ≤ configured limit; status if exceeded | measured |
| P-15 | Permutation of detection rows | permute input | Enumerate | Same assignment set up to row mapping | 1e-10 |
