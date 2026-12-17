# G4 — Production Assignment-Cap Comparison

**Project:** RHAN-ATLAS
**Workstream:** G4 recovery / production adoption
**Date:** 2026-12-04
**Candidate:** P3-SYS (systematic resampling, mass_desc, 512 particles, ADR-017 Option A)
**Status:** Experimental; no production changes made

## 1. What the cap controls

`assignment_cap` is the maximum number of retained assignment hypotheses in the
enumeration result (`rhan_atlas/inference/branch_bound.py`, `murty.py`). It is
**not** merely a compute budget: when the number of structurally valid
assignments exceeds the cap, the enumerator returns a top-K set plus a residual
mass bound; `complete` is set only if `tail_bound <= tail_tolerance` (default
1e-4). Exceeding the cap therefore truncates the posterior and can mark the
result `INCOMPLETE`. Production `BeliefFilter` does not fail closed on
incomplete results — it proceeds with the retained (truncated) assignments and
renormalizes; status becomes `INCOMPLETE` (`ASSIGNMENT_TAIL`). P3's joint
enumeration fails closed on incomplete epochs (returns no options).

The same cap also governs `assignment_work_cap = particles_parent * assignment_cap`
in the runtime config (`rhan_atlas/config/runtime.py`).

## 2. Configurations compared

| Label | Cap | Role |
|---|---|---|
| P3-SYS @ 64 | 64 | Current production cap |
| P3-SYS @ 256 | 256 | Experimentally validated G4 cap |
| P3-SYS @ 512 | 512 | Diagnostic full-support reference |

Reference posterior for KL: `exact_posterior` at cap 256 (contract) and cap 512
(diagnostic). Particle budget 512, systematic resampling, frozen `mass_desc`
ordering, unchanged thresholds.

## 3. Enumeration completeness (T=1, 1000 reconstructed canonical cases)

| Cap | Complete | Incomplete | Rate |
|---|---|---|---|
| 64 | 763 | 237 | 76.3% |
| 256 | 922 | 78 | 92.2% |
| 512 | 1000 | 0 | 100% |

Incomplete cases at cap 64: 237 cases, n,m in {(2,4):82, (3,4):78, (3,3):77},
with 86–304 structurally valid assignments (median tail bound 0.280).
Incomplete cases at cap 256: 78 cases, all (n=3,m=4) with exactly 304 valid
assignments; cap 256 retains 256, tail bound 0.015–0.060 (median 0.0287).
Cap 512 captures all 304, so all 1000 cases complete.

T=2 (300 cases, n,m <=2): all caps complete (100%).

## 4. Inference accuracy (fair subset: cases complete at ALL caps)

Restricting to the 153 T=1 cases complete at cap 64 (so cap is not the binding
constraint), all three caps yield identical per-detection KL:

| Cap | median | p95 | p99 | n_reps |
|---|---|---|---|---|
| 64 | 0.00255 | 0.02917 | 0.03884 | 459 |
| 256 | 0.00255 | 0.02917 | 0.03884 | 459 |
| 512 | 0.00255 | 0.02917 | 0.03884 | 459 |

T=2 (100 cases, all complete at 64): median 0.00048, p95 0.02601,
p99 0.04053 for all caps.

Conclusion: when the cap does not bind, accuracy is identical. The cap affects
*coverage* (which cases can run), not per-case accuracy.

## 5. Engineering performance

Enumeration runtime scales with cap; representative per-case epoch-0 times from
the diagnostic runs: cap 64 ≈ 0.001–0.004s, cap 256 ≈ 0.003–0.012s, cap 512
≈ 0.006–0.025s on the canonical cases. Peak RSS unchanged at this scale
(particle budget dominates). Worst-case enumeration (n=3,m=4) at cap 512
remains under ~0.03s. No memory-limit breach observed.

## 6. Operational implications

- Cap 64: 23.7% of T=1 cases fail closed in P3 joint mode (high-detection
  (2,4),(3,3),(3,4)). In production single-epoch filter mode these would run
  truncated with `INCOMPLETE` status and tail mass up to ~0.74.
- Cap 256: 7.8% fail closed (only (3,4)); tail mass 0.015–0.060.
- Cap 512: 0% fail closed on the canonical population.

## 7. Conclusion

Accuracy is identical whenever the cap captures full support. The cap decision is
therefore a coverage/operational trade-off, not an accuracy trade-off. Cap 512
is the only setting that makes the entire canonical T=1 population complete;
cap 256 leaves 7.8% incomplete; cap 64 leaves 23.7% incomplete.

Machine-readable results:
`scratch/g4_birth_recovery/results/capcmp_T1_200.json`,
`capcmp_T2_100.json`,
`incomplete_cap64_T1.json`, `incomplete_cap256_T1.json`,
`incomplete_cap512_T1.json`.
EOF