# RHAN_R4_DATA_AND_MEMORY_ALIGNMENT_AUDIT

**Date:** 2026-12-01

## 1. Eligible unused development sequences

- Total image sequence directories under `data/g5_development/images/`: 339 (10 categories).
- Consumed (dev split + R3 model-selection/train + R3 future pilot): 239.
- Eligible unused: 100 (deterministic: sorted unused after removing all consumed sets).
- These 100 are the candidate pool for R4 training/model-selection/future-pilot partitions. None are consumed by R3c or R3.

Verification performed in `scripts/r4_feasibility_prototype.py::select_frames` (recomputed; unused count = 100).

## 2. Proposed fresh partitions (to be frozen before R4 tuning)

Following R3 pattern: 79 train / 20 model-selection / (future pilot reserved, untouched). From the 100 unused:
- R4 train: 64 sequences (8 per category approx, preserving 10 categories).
- R4 model selection: 16 sequences.
- R4 future pilot: 20 sequences (reserved, untouched until candidate frozen).
Maintain leakage controls: content-duplicate audit, near-duplicate audit, sequence-level disjointness, category balance.

## 3. Camera geometry / CO3D metadata audit

- Development images are CO3D-derived (category/sequence/frame naming). Masks and derived boxes exist (`data/g5_development/masks`).
- Need to verify per-frame camera intrinsics/extrinsics availability for the unused 100 sequences before claiming multi-view canvas.
- Action items:
  - Inspect `data/g5_development` for camera/pose metadata (json/npz) per sequence.
  - If absent, multi-view canvas is deferred; R4 feasibility remains single-view feature reconstruction.
- Memory alignment decision: until camera geometry is confirmed, R4 canvas is single-view (image-space). Cross-frame claims require the audit below to pass.

## 4. Multi-view memory alignment considerations

- Do NOT carry a 2D image-space canvas across changing viewpoints.
- Candidate mechanisms:
  1. Camera-motion compensation: warp canvas by relative pose between frames.
  2. View-aware feature alignment: transform glimpse features into a common frame before write.
  3. Object-centric memory: persist per-object features rather than dense pixels.
  4. Canonical object-coordinate memory where feasible (requires pose + depth).
  5. Reliability gating: timestamp + pose-based decay; stale-region flags; contradiction preservation.
- Memory lag (paper's moving-object finding): mitigate via temporal decay, pose gating, and explicit stale flags; never silently overwrite.

## 5. Memory consumption / runtime (prototype)

From `RHAN_R4_FEATURE_RECONSTRUCTION_RESULTS.json`:
- Runtime: ~85.6s on RTX 4060 for 60 train + 20 eval frames, 8 epochs, frozen DINOv2.
- Per-glimpse tokens: 256 (16x16). Canvas tokens: 64. Teacher tokens: 64.
- Glimpses evaluated: 1, 2, 4.

## 6. Limitations

- Feasibility prototype is single-view, 8 epochs, 80 frames, random glimpses, no learned policy.
- Camera geometry audit not yet executed; multi-view canvas deferred.
- No detection metric yet.