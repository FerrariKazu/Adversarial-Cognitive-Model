# G1 threshold specification (PROPOSAL 0.1, 2026-12-23)

Status: **proposal APPROVED in principle by the project owner on 2026-12-23 ("I approve of the G1 threshold proposal and I am also okay with making it slightly more flexible, but for now I accept"). No threshold is frozen in code yet:** freezing needs a recorded freeze record with a derivation id (see section on freezing), and GPU reproducibility is still open. `default_gate_specs()["G1"]` still has `threshold = None`, so every G1 verdict is BLOCKED until a person approves and freezes a spec. G1 also requires B-001 (Stage 0A reference availability) and B-005 (pinned weights SHA-256) at final-test scope.

## 1. What G1 judges

G1 judges the **frozen encoder and feature cache (W0)**. Its only criterion is:

| Criterion | Direction | Meaning |
|---|---|---|
| `stage0a_feature_parity_abs_diff` | `<=` | maximum absolute per-component difference between this extractor's float32 feature vector and the Stage 0A reference extraction on the same images, with identical preprocessing |

Its invariants are structural: `encoder_revision_pinned`, `weights_sha256_recorded`, `cache_receipts_verified`, `extraction_resumable_bitexact`, `feature_provenance_complete`.

## 2. Freezing and passing are separate events

- **Freeze** = the owner records a threshold, `min_clusters` from the power analysis (or a stated `min_clusters >= 2`) and a derivation id (`preregistered:...` or `dev-derived:...`) for the exact GateSpec, before any sealed partition is opened.
- **Pass** = the frozen spec meets a real sealed-test evaluation where the conservative upper bound of the interval is at or below the threshold, every invariant holds, every blocker is resolved and the cluster count meets `min_clusters`.
- A frozen threshold is **not** a statement that the GPU path is correct. GPU/CPU reproducibility is an outstanding validation requirement (see section 5); it is recorded as uncompleted and is never inferred from the tolerance.
- Once frozen, the number is not edited to accommodate experimental results. A result that misses it is reported.

## 3. Proposed numerical tolerance and derivation

**Proposed value:** `stage0a_feature_parity_abs_diff <= 1e-4` on **L2-normalised float32 feature vectors** (per component, maximum absolute difference).

Derivation (a priori from float32 arithmetic, not from any gate result):

- The pinned encoder is ViT-B/14 with width 768 and a 14 × 14 patch grid. Each feature component is a float32 accumulation of order 768 multiply-add terms. A standard bound for float32 accumulation error is `O(sqrt(768) * eps_f32)`, where `eps_f32 = 2^-24 ≈ 6e-8`, giving about `1.7e-6` for an unnormalised dot product.
- Preprocessing (resize to the pinned crop, normalisation with mean/std, float32 conversion) introduces rounding before the encoder of at most about `1e-5` in normalised input units on the same code path.
- Combining the two terms gives an expected same-device, same-code-path difference of about `1e-5`. A safety factor of about ten gives **`1e-4`**, which still detects a changed preprocessing constant, a wrong resize filter, a missing normalisation, a different pooling token or a wrong checkpoint: each of those changes features by orders of magnitude more than `1e-4`.
- The derivation must be re-checked at freeze time against the actual Stage 0A extraction: record the measured maximum difference of a same-device re-extraction inside the freeze record. If the measured same-device spread exceeds `1e-4`, the spec is not frozen: investigate the cause; do not widen the number to hide it.
- The comparison unit is a fixed calibration set of at least 64 images spanning at least 8 sequences and at least 4 object categories, chosen by a recorded seed and listed by hash. The final-test interval resamples whole sequences, not frames.

`min_clusters`: from the power analysis on the calibration set's sequence-level differences (`plan_paired_power` with the minimum effect that matters, supplied by the owner). No number is proposed here.

## 4. Conditions under which the feature cache is valid

A feature cache is considered valid for a run only if **all** of the following hold; if any fails, the cache is invalid and must be rebuilt:

1. **Encoder identity**: `encoder_id` is the pinned revision and weight hash (`name@<rev12>#<sha12>`), and the recorded weights SHA-256 equals the expected value (B-005).
2. **Preprocessing identity**: the resize, crop, normalisation, dtype (float32) and token layout hash equal the frozen specification.
3. **Store integrity**: the feature store's receipts/Merkle root verify on open; no receipt is missing.
4. **Provenance completeness**: every cached vector has a source record with dataset id, sequence/scene id, view id and encoder id; no gaps.
5. **Parity**: a held-out calibration subset from the same store differs from a fresh Stage 0A reference extraction by at most the frozen tolerance.
6. **Resume exactness**: an interrupted extraction resumed from the cache produces bit-identical features to an uninterrupted extraction on the same machine and library versions.
7. **Device honesty**: the cache records the device and library versions used. A CPU cache and a GPU cache are separate; a GPU cache is valid only after the GPU validation in section 5.

## 5. Outstanding validation requirement: GPU reproducibility

The tolerance in section 3 is derived for the same device and code path. It does **not** establish GPU correctness or CPU/GPU equivalence.

Required, recorded as uncompleted until done (B-002, B-005):

- run the pinned encoder on the same fixed calibration set on the target GPU in float32 and, separately, in the AMP/fp16 mode used for training;
- report the maximum absolute difference and a sequence-clustered interval against the CPU reference (no threshold is assumed; report the measured values);
- record GPU model, driver, CUDA, cuDNN and PyTorch versions;
- state explicitly whether a cache built on one device may be reused on another (default: no).

If GPU parity is not measured, G1 may still be discussed as a CPU/Stage-0A parity result only, and the GPU requirement stays open.

## 6. Freeze procedure

1. Confirm B-001 reference availability and B-005 weights hash.
2. Measure the same-device Stage 0A parity on the fixed calibration set and record the derivation id (`preregistered:g1_spec_v1` if fixed from the arithmetic above; `dev-derived:...` if measured on DEV).
3. Owner writes the frozen file (e.g. `configs/prereg/g1_spec_v1.json`) with the tolerance, `min_clusters` from the power analysis and the derivation id; keep it outside the run directory and record its hash.
4. Freeze into the vault before any sealed look; one look, irrevocable, and report the result whatever it is.

Commands shown in [`SCIENTIFIC_GATES.md`](SCIENTIFIC_GATES.md) apply: the template is written by `rhan validate --run-dir RUN --template` and a frozen file is supplied with `--specs`.
