# RHAN_R4F — Evidence-Preserving Memory Specification

Generated: 2026-12-02. Stage: R4f-B. Status: SPECIFICATION (no implementation yet).

## 1. Motivation

R4e-B showed that a single recurrent canvas (additive residual and gated variants)
improves reconstruction from 1 to 4 glimpses but does not beat a no-canvas
decoder that pools all glimpse tokens (D: 1.939 vs B: 1.831 whole-grid MSE at 4
glimpses). The mechanism audit (R4f-A) identifies the likely causes:

- compression of all observations into one fixed-size canvas state;
- in-place overwrite of earlier evidence by later writes;
- a reconstruction objective that does not reward retention;
- a training-exposure asymmetry that must be controlled.

R4f therefore investigates an append-only evidence memory that preserves
original observations while allowing learned retrieval, association,
consolidation, and contradiction preservation.

## 2. Design goals

1. Add new observations without destroying earlier records.
2. Retrieve relevant evidence with learned queries over multiple observations.
3. Associate observations that refer to the same spatial region or entity.
4. Preserve contradictions instead of averaging them into false certainty.
5. Consolidate higher-level representations while retaining access to originals
   and provenance.
6. Stay practical on an RTX 4060 with cached DINOv2 features and bounded capacity.

## 3. Conceptual representation

Each observation contributes evidence records:

- feature representation (patch tokens or region features);
- spatial coordinates (scene x/y, scale, footprint);
- observation identity (sequence, frame index, glimpse index);
- scale;
- source provenance (teacher, standardization stats, acquisition receipt);
- visibility / coverage mask;
- reliability (confidence = token norm, or a learned score);
- relations to previously retained evidence (similarity, contradiction).

The memory is a set of records, not a single state. Retrieval is a learned
attention operation over the set.

## 4. Architecture (candidate: bounded evidence memory)

Memory store: M evidence slots, each of dimension d (default d=128), plus
metadata (coords, scale, provenance id, reliability). Slots are filled
append-only up to M; when full, a learned eviction/consolidation policy
(conservative: evict lowest-reliability slot, or consolidate pairs) is applied.

Components:
- encoder: project DINOv2 patch tokens to d (shared with glimpse_proj).
- positional encoding: 2-D sinusoidal over scene coords (shared).
- write: append projected tokens to memory; no overwrite of existing slots.
- read (retrieval): grid queries cross-attend to all memory slots, with
  attention weights exposing provenance.
- association head: pairwise similarity between slots (cosine in feature space)
  producing an association matrix; used for retrieval bias and contradiction
  detection.
- contradiction head: a binary classifier over pairs of slots sharing spatial
  overlap but differing in features beyond a threshold.
- consolidation: a learned pooling over associated slot groups producing a
  summary slot, while retaining the originals (summary is additive, originals
  remain addressable).
- decoder: linear d -> 768 reconstructing the teacher grid.

## 5. Training

Matched across all arms:
- identical images, teacher features, glimpse locations, zooms, coords, targets,
  eval masks, observation ordering;
- same optimizer (Adam, lr 1e-3), grad clip 1.0, 12 epochs, batch size 1;
- same seeds (20261203, 20261204, 20261205);
- same training exposure: every arm trained with a separate forward per glimpse
  count (1,2,3,4) to remove the R4e-B asymmetry;
- standardization from the training partition only.

Loss: MSE at 1/2/4 glimpses (reconstruction) plus auxiliary terms:
- retrieval loss: cross-entropy that grid cells attend to the correct glimpse's
  slots;
- association loss: contrastive over spatially-overlapping slots;
- contradiction loss: binary cross-entropy on synthetic contradictions.
Weights are fixed before training (no tuning on selection data).

## 6. Evaluation metrics

Reconstruction (as in R4e-B): 1/2/4-glimpse cosine, whole-grid MSE,
observed/newly/previously/unobserved MSE, coverage.

Evidence-specific:
- retention: MSE on the first glimpse's footprint after 4 glimpses (must not
  degrade beyond 5%);
- retrieval accuracy: fraction of grid cells whose top-attended slot belongs to
  the glimpse that observed that cell;
- memory-state change: cosine distance between memory after n and n-1 glimpses
  (should grow, then plateau);
- provenance preservation: fraction of slots retaining a valid provenance id;
- contradiction handling: AUROC on a small held-out set of conflicting pairs.

## 7. Candidate-selection criteria (pre-registered)

A candidate qualifies only if ALL hold on the model-selection partition:
1. Improvement from 1 to 4 glimpses (whole-grid MSE decreases; LCB95 of
   MSE1 - MSE4 > 0).
2. Improvement over the no-canvas learned baseline at 4 glimpses (MSE4 <
   no-canvas MSE4 in every seed).
3. Preservation of previously acquired evidence (first-glimpse-region MSE at 4
   <= 1.05 x the same at 1).
4. Retrieval accuracy > 0.5 on the model-selection partition.
5. Provenance preserved for >= 95% of slots.
6. Contradiction AUROC > 0.6 (or documented inability to test).
7. Consistency across sequences and seeds (C1 in >= 2/3 seeds).
8. Practical memory/compute (RTX 4060, bounded slots, cached features).

A candidate that only improves reconstruction does not qualify.

## 8. Benchmarks (matched)

1. Direct spatial scatter (geometric reference).
2. No-canvas learned decoder.
3. Existing gated canvas.
4. New evidence-memory candidate.

## 9. Population plan

- The consumed model-selection partition (50 sequences) is redesignated as
  additional training/development data, recorded explicitly.
- Fresh model-selection (>= 50 sequences) and replication (>= 50 sequences)
  populations must be acquired with physical-object separation (first-token
  groups disjoint across partitions), per the object-independence audit.
- The existing replication partition is compromised (first-token overlap in
  every category) and must be replaced before any candidate is frozen.
- Sequence counts must be justified by actual eligible object groups, not
  assumed 5 sequences = 5 objects.

## 10. Relationship to RHAN

This establishes a credible memory foundation (retention + retrieval +
association + consolidation + contradiction preservation) that can later support
RHAN's belief-update mechanism. It does not by itself satisfy RHAN's ambitions
(object-centric representations, reliability, uncertainty, adaptive
acquisition); those remain future work.

## 11. Boundaries

No modification to R3c, ADR-016, Option B, S-02/S-09, G5 margin/alpha, or
historical R4 results. No detector integration, no holdout plaintext access,
no H-7/H-8, no confirmatory G5, no Git commits. Replication partition (old or
replacement) stays sealed until a candidate is frozen.
