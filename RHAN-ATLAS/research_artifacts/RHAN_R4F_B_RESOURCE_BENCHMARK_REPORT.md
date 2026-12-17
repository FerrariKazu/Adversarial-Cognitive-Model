# RHAN-ATLAS — R4f-B Task E: resource benchmark

Generated: 2026-12-02T16:52:25.067225+00:00
Hardware: RTX 4060 (8.59 GB VRAM), torch 2.11.0+cu130

## 1. Limits

- Peak VRAM <= 7.5 GB: PASS
- Host RSS <= 7.0 GB: PASS
- Train <= 15 min/run: PASS (projected 6.12 min)
- Eval <= 10 min: PASS (projected 0.08 min)
- Throughput >= 1 fps: PASS
- All limits satisfied: True

## 2. Per-model throughput (fps) and peak VRAM (GB)

| model | glimpses | eval fps | train fps | eval VRAM | train VRAM |
|---|---:|---:|---:|---:|---:|
| EvidenceMemoryModel | 1 | 199.56 | 74.26 | 0.06 | 0.16 |
| EvidenceMemoryModel | 2 | 131.21 | 49.21 | 0.07 | 0.17 |
| EvidenceMemoryModel | 3 | 95.86 | 33.64 | 0.08 | 0.18 |
| EvidenceMemoryModel | 4 | 78.36 | 26.14 | 0.08 | 0.18 |
| NoCanvasModel | 1 | 493.46 | 203.70 | 0.07 | 0.16 |
| NoCanvasModel | 2 | 383.02 | 175.24 | 0.07 | 0.17 |
| NoCanvasModel | 3 | 296.26 | 149.61 | 0.07 | 0.18 |
| NoCanvasModel | 4 | 241.98 | 125.57 | 0.07 | 0.18 |
| GatedCanvasModel | 1 | 528.02 | 209.80 | 0.04 | 0.07 |
| GatedCanvasModel | 2 | 287.51 | 90.38 | 0.04 | 0.09 |
| GatedCanvasModel | 3 | 168.65 | 81.46 | 0.04 | 0.11 |
| GatedCanvasModel | 4 | 127.75 | 53.60 | 0.04 | 0.14 |

## 3. Slot allocation (EvidenceMemoryModel)

- Capacity: 1024 records x 128 dim.
- At 4 glimpses: 1024 records (no overflow, no eviction within scope).

## 4. Boundaries honoured

- Fresh MS results not used for tuning.
- Replication population not used.
- No limits relaxed.

