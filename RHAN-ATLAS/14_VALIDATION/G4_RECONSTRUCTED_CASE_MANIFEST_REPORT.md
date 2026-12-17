# G4 — Reconstructed Case Manifest Report

**Project:** RHAN-ATLAS
**Workstream:** G4 recovery / reproducibility
**Date:** 2026-12-04

## 1. Historical vs reconstructed evidence

The original frozen G4 batches (`g4_batch0..3.json`) contain aggregates and
per-case metric scalars but **not** serialized case specifications. Therefore an
exact replay of the original historical cases is impossible. This package
reconstructs the canonical-seed population using the same generator
(`g4_forensics.make_case`, seed 777) and records the distinction explicitly.

- Historical frozen evidence: `g4_batch0..3.json` (aggregates, preserved
  unchanged).
- Reconstructed evidence: `scratch/g4_birth_recovery/repro/case_specs_T*.json`
  (serialized case specifications, deterministic IDs, seeds, config, hashes).

No claim of exact replay of unavailable frozen case specifications is made.

## 2. Reconstructed population

| T | Cases | n range | m range | Source generator |
|---|---|---|---|---|
| 1 | 1000 | 1–3 entities | 1–4 detections | make_case, seed 777 |
| 2 | 300 | 1–2 entities | 1–2 detections | make_case, seed 777 |

Case IDs: `G4-T{t}-{index:04d}` (e.g., `G4-T1-0000`).

## 3. Case spec contents

Each case record contains:
- `case_id`, `case_index`, `t`, `n_entities`, `n_detections`
- `generation_seed_component` = 777 (population seed)
- `case_rng_seed` = 20261204 + 1000000*t + ci*97 (per-case RNG seed used in
  forensic runs)
- `initial_entities`: entity_id, mean (8), sqrt_cov (8x8)
- `observations`: epoch, timestamp_ns, detections (geometry, masses, priors)

Model config: q_pos=0.1, q_vel=0.1, survival_probability=1.0,
clutter_log_density=-2.0.

## 4. Enumeration completeness flags (per case, recorded in cap-incomplete runs)

- T=1 @ cap 64: 763 complete / 237 incomplete
- T=1 @ cap 256: 922 complete / 78 incomplete (all n=3,m=4, 304 valid)
- T=1 @ cap 512: 1000 complete / 0 incomplete
- T=2 (all caps): 300 complete / 0 incomplete

## 5. Per-case reference and P3-SYS results

- Full-scale lock-in results (20 reps): `scratch/g4_birth_recovery/results/lockin/T1_b0..b4.json`,
  `T2_b0..b5.json` — contain per-case `mode_data` (per-rep KL, assign KL,
  unique histories) and `var_summary`.
- Single-run validation: `forensic_T1_val.json`, `forensic_T2_val.json`.
- Cap comparison: `capcmp_T1_200.json`, `capcmp_T2_100.json` (per-case
  `per_cap` with completeness, n_options, tail bounds, per-rep KL vs contract
  and diagnostic references).

## 6. Reproducibility package files

| File | Contents |
|---|---|
| `scratch/g4_birth_recovery/repro/case_specs_T1.json` | 1000 serialized T=1 cases |
| `scratch/g4_birth_recovery/repro/case_specs_T2.json` | 300 serialized T=2 cases |
| `scratch/g4_birth_recovery/repro_package.py` | Generator script |
| `scratch/g4_birth_recovery/cap_compare.py` | Cap comparison runner |
| `scratch/g4_birth_recovery/cap_incomplete.py` | Incomplete-case diagnostic runner |
| `scratch/g4_birth_recovery/p5_forensic_tail.py` | Forensic runner (T=1/T=2, reps) |

Hashes:
- `case_specs_T1.json`: sha256 0540aa3ba2a76ce392f96b6ee58c172341c5fd2a301e6daff88f4475c3793eec
- `case_specs_T2.json`: sha256 b6c51e2951c70baadf8dba910b72f60ed99a63b49336c94620dff3cd4aaaadde

## 7. Reproduction commands

```
# Regenerate case specs
python3 scratch/g4_birth_recovery/repro_package.py

# Full-scale lock-in (T=1, 5 batches x 200 cases x 20 reps)
for s in 0 200 400 600 800; do
  PYTHONPATH=. python3 scratch/g4_birth_recovery/p5_forensic_tail.py --t 1 --n-cases 200 --n-rep 20 --start-case $s --out scratch/g4_birth_recovery/results/lockin/T1_b$((s/200)).json
done

# Cap comparison
PYTHONPATH=. python3 scratch/g4_birth_recovery/cap_compare.py --t 1 --n-cases 200 --n-rep 3 --caps 64,256,512 --out scratch/g4_birth_recovery/results/capcmp_T1_200.json

# Incomplete-case diagnostics
PYTHONPATH=. python3 scratch/g4_birth_recovery/cap_incomplete.py --cap 256 --t 1 --n-cases 1000 --out scratch/g4_birth_recovery/results/incomplete_cap256_T1.json
```

## 8. Environment / dependencies

Python 3, numpy, scipy (logsumexp). Source hashes recorded in production cap
comparison report. No new dependencies added.

## 9. Limitations

- Reconstructed cases are not bit-identical to the unavailable frozen case
  specifications; they reproduce the canonical seed-777 population and its
  statistical properties, not the exact historical instances.
- Enumeration completeness and tail bounds are reported per cap; omitted
  posterior mass for incomplete cases is bounded by the reported tail bound.
- Per-case P3-SYS results exist only for complete cases (incomplete joint
  cases return no options and are reported as coverage gaps).
EOF