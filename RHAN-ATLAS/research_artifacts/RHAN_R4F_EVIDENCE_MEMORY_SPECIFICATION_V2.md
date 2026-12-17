# RHAN_R4F — Evidence-Preserving Memory Specification (V2)

Generated: 2026-12-02. Stage: R4f pre-flight. Status: SPECIFICATION (implementation exists; see scripts/r4f_models.py).

## 0. Implementation status (discrepancy correction)

An EvidenceMemoryModel is implemented in `scripts/r4f_models.py` and smoke-tested
(2-epoch training loss decrease on 20 dev frames). This V2 specification revises
the architecture and supervision to correct deficiencies identified in pre-flight.
The V1 specification (`RHAN_R4F_EVIDENCE_MEMORY_SPECIFICATION.md`) is preserved
as the historical record; V2 supersedes it for experiment design. Source hash of
`scripts/r4f_models.py` is recorded in `RHAN_R4F_IMPLEMENTATION_TEST_REPORT.json`.

## 1. Experimental scope (explicitly recorded)

R4f operates on **multiple uniform crops of a single RGB frame**. There is no
cross-frame temporal memory and no 3D object association in this stage. Each
"sequence" provides multiple glimpses (crops) of one image; the teacher is a
DINOv2 feature grid for that image. All R4f claims are limited to this scope.

## 2. Design goals (unchanged from V1)

1. Add new observations without destroying earlier records.
2. Retrieve relevant evidence with learned queries over multiple observations.
3. Associate observations referring to the same spatial region.
4. Preserve contradictions instead of averaging them into false certainty.
5. Consolidate higher-level representations while retaining access to originals.
6. Stay practical on an RTX 4060 with cached DINOv2 features and bounded capacity.

## 3. Two-component architecture

### 3.1 Immutable evidence store

Retains original evidence records. Original records are **never overwritten or
silently evicted** during an observation episode.

Each record stores:
- feature representation (projected glimpse tokens, d=128);
- spatial coordinates (scene x/y, scale, footprint mask);
- observation identity (sequence, glimpse index, frame index);
- scale;
- source provenance (teacher id, standardization stats id, acquisition receipt);
- coverage mask (observed / unobserved);
- original evidence identifier (unique per record).

Capacity: predefined maximum number of glimpses G (default 4) × tokens per
glimpse T (256) = 1024 records. Within a single episode (<=G glimpses) all
records are retained; no eviction occurs. Overflow handling is defined in 3.3.

### 3.2 Mutable retrieval and consolidation layer

Supports:
- learned retrieval (cross-attention from grid queries to evidence records);
- spatial association (pairwise similarity over records sharing spatial overlap);
- evidence comparison (feature distance for contradiction detection);
- summary representations (consolidated slots that retain references to all
  contributing source records);
- contradiction detection (binary classifier over record pairs).

Summaries **must retain references** to all contributing source evidence records
(provenance of provenance). Summaries are additive; originals remain addressable.

### 3.3 Overflow handling

For the first experiment, retain **all** evidence within the predefined maximum
number of glimpses (G=4). No eviction during an episode. If an episode exceeds
G glimpses (not in scope for R4f), the overflow policy is: evict lowest-
reliability records, but **only** after logging a provenance-preserving audit
entry; silent destruction of original evidence is forbidden (test 7).

**Reliability is NOT the feature norm.** Feature L2 norm is an unverified proxy
and must not be used as evidence reliability or eviction priority (Task B).
Reliability, if used at all, must be a learned score or a documented heuristic
(e.g., coverage area, teacher confidence) with justification. For R4f V2 the
default is: no reliability-based eviction within scope; all records retained.

### 3.4 Retrieval supervision (multi-positive)

- A grid cell may be observed by multiple glimpses (overlapping observations).
- Retrieval targets are **sets** of relevant record indices, not a single
  arbitrary "correct" glimpse.
- Locations classified as: fully observed, partially observed, unobserved,
  overlapping.
- Retrieval accuracy = fraction of grid cells whose top-1 (or top-k) attended
  record belongs to the relevant set for that cell.
- Baselines: random retrieval, coverage-frequency (attend to most frequent
  covering glimpse), location-only (attend by spatial proximity only).
- Chance performance computed from the candidate-slot distribution (not assumed
  1/M).

### 3.5 Association

Spatial overlap does not imply semantic or physical-object identity. Association
is computed over spatially overlapping records; it is **not** assumed to track
object identity. Feature similarity is a retrieval bias, not an identity claim.

### 3.6 Contradictions

Conflicting evidence records are preserved independently (not averaged). Synthetic
contradictions may be used for controlled mechanism tests; they are **not** proof
of real-world contradiction understanding. If genuine conflicting evidence cannot
be adequately defined and tested, C6 is recorded as NOT ASSESSED (does not pass).

## 4. Training (matched)

Identical to V1 plus:
- every arm trained with a separate forward per glimpse count (1,2,3,4);
- standardization from training partition only;
- auxiliary losses: retrieval (multi-positive cross-entropy), association
  (contrastive over spatially-overlapping records), contradiction (BCE on
  synthetic pairs) with fixed weights set before training.

## 5. Evaluation metrics

Reconstruction: as in R4e-B (1/2/4-glimpse cosine, whole-grid MSE,
observed/newly/previously/unobserved MSE, coverage).

Evidence-specific:
- retention: first-glimpse-region MSE at 4 <= 1.05 × same at 1 (absolute
  values reported);
- retrieval accuracy: top-1 and top-k vs baselines; chance from slot distribution;
- memory-state change: cosine distance between memory after n and n-1 glimpses;
- provenance preservation: 100% valid provenance for retained original records;
  summaries retain source references;
- contradiction: AUROC on synthetic pairs; NOT ASSESSED if genuine conflicts
  undefined.

## 6. Resource limits (specified before results)

- Target hardware: RTX 4060 8GB, 7GB RAM.
- Peak VRAM limit: 7.5 GB.
- Memory capacity: 1024 records × 128 dim.
- Runtime: training <= 15 min/run (800 frames, 12 epochs); eval <= 10 min.
- Throughput: >= 1 frame/sec eval.

## 7. Boundaries

No R3c/ADR-016/Option B/S-02/S-09/G5 margin changes, no holdout plaintext,
no H-7/H-8, no confirmatory G5, no detector integration, no Git commits.
Replication partition sealed until candidate frozen. Cross-frame temporal memory
and 3D association are explicitly out of scope for R4f.