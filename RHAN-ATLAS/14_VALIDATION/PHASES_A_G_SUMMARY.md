# Phases A-G Summary (2026-12-06)

## Contradictions with instructions
None found in execution. Boundaries honored: use_p3_sys remains False in normal config; no threshold/matrix/ADR edits (drafts only); no holdout; no G5 training/download; no commits; 0.5s assertion untouched.

## Phase / Finding / Status
| Phase | Finding | Status |
|---|---|---|
| A | T=2 reference "failure" is metric mismatch: filtering particles vs smoothed exact (median 0.0922); filtering-vs-filtering median 0.0037. P3-SYS smoothed. BeliefFilter reported marginals remain filtering. | Documented; owner decision D1 open. |
| B | Per-seed counts vary (17/18 for N*p=17.5); aggregate bias 4e-05 over 2000 seeds. Test strengthened (floor/ceil + 0.001 tol). | Implemented + tests pass (7/7). |
| C | 512-particle P3-SYS on small cases: 20/20 complete, median KL 0.0003. Resampling is over option space, not parent x option. Fearnhead-Clifford changes listed. | Documented; not implemented. |
| D | Worst case 35.69s (enum 29.20, state 5.21, UKF 0.83). Pre-count shortcut implemented (incomplete cases 0.10s). Lazy construction deferred (byte-identical unverified). 0.5s assertion untouched. | Partial; decision D2. |
| E | ADR-022 revision + matrix row drafted (unapplied), citing files/hashes/commands; superseded statements appended. | Draft only. |
| F | All 1019 CO3D sequences exposed; 0 locally eligible. Acquisition spec for 150 eval + training seqs documented. | Documentation only. |
| G | G6-S synthetic acceptance contract drafted with proposed thresholds. | Draft for freeze. |

## Open decisions
See OPEN_DECISIONS.md (D1 metric semantics, D2 latency budget, D3 bias test, D4 ADR application).

## Blockers
- D1 must be resolved before G4 certification claim.
- Owner approval required before applying ADR/matrix edits, holdout, G5, commits.
- Lazy state construction requires byte-identical verification before implementation.

## Machine-readable results
- scratch/diag_phase_a.py output (50 cases): p3_vs_filtering median 0.1275, p3_vs_smoothed 0.0159.
- scratch/diag_phase_c.py output (20 cases): median 0.0003.
- scratch/diag_bias_per_seed.py output: max abs diff 4e-05.
- /tmp/prof.py: 35.69s worst case.