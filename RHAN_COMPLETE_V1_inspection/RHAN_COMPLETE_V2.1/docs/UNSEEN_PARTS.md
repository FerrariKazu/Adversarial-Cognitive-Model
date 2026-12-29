# Unseen parts and hypothesis generation (step 7)

## F1 Detection
Novelty is scored by k-nearest-neighbour distance to training part features. Splits are cluster-disjoint (no sequence/cluster appears in both train and test). Metrics: AUROC and detection rate at a stated false-alarm rate. No threshold claims are made.

## F2 Hypothesis generation
Interface: `HypothesisGenerator(image, mask) -> Hypothesis` with `geometry`, `label="hypothesis"`, and provenance `PREDICTED`. `Hypothesis` and `Hypothesis.from_dict` reject every provenance except `PREDICTED`. The ledger refuses PREDICTED records; a test proves this.

Model code and weights live outside the repository under `~/rhan_models/<name>/`, one virtual environment per model. Nothing is vendored.

| Backend | Licence | Note | Status on RTX 4060 (8 GB) |
|---|---|---|---|
| TripoSR | MIT | first backend; code revision `107cefdc244c39106fa830359024f6a2f1c78871`, weights revision `5b521936b01fbe1890f6f9baed0254ab6351c04a`; external venv at `~/rhan_models/triposr/` | run on RTX 4060: 40.54 s, 2507.5 MB peak VRAM (chunk 2048, mc 256; CPU marching-cubes shim) |
| Stable Fast 3D | Stability licence, gated | owner must accept terms on Hugging Face | not run; gated |
| Hunyuan3D 2mini | Tencent community licence; does not apply in the EU, UK or South Korea | regional restriction stated | not run |
| World Tracing (r107) | CC BY-NC-ND 4.0, non-commercial research only | external checkout, unmodified; authors tested on 80 GB cards | expected to fail at 8 GB; use the 24 GB command below |

Peak VRAM and seconds per image are recorded per backend after a run. Only TripoSR was run in this build; the other backends remain unrun.

World Tracing README command (quoted from `haoz19/world-tracing` README, object model `r107`):
`python examples/infer_rgba.py --image examples/test_images/object/obj014_leather_briefcase.png --ckpt r107 --config r107 --out /tmp/wt_obj014.rrd`

## F3 Bake-off
Fixed before any result: metric = Chamfer distance; alignment = rigid ICP on the observed region before scoring. Score on the occluded region only and on the full object. On the occluded region both directions are scored there: occluded ground truth to nearest prediction, and predicted points whose nearest ground-truth point is occluded to nearest occluded ground truth. A perfect full-object prediction scores 0. Every backend is reported, including losers.