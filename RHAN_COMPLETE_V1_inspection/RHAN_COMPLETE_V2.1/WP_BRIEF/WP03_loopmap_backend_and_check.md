# WP03 - LoopMap geometry backend + environment check (D-130..139) - NOT design-first

Read first: `00_MASTER_BRIEF.md`; `rhan/replay/geometry.py` (`GeometryBackend` Protocol, `GeometryLayer`, `ColmapBackend`, `PlyBackend`); `rhan/replay/recorder.py`; `docs/` replay notes.

## Goal
A real geometry backend for the 3D replay, using LoopMap (facebook/loopmap, FAIR Noncommercial Research License, gated; the owner has access). Research use only. No silent fallbacks.

## Facts (from the LoopMap README and the owner's measurements on the RTX 4060)
- API: `LoopMapper.from_pretrained("facebook/loopmap", device="cuda")` or `LoopMapper.from_checkpoint(path, device="cuda")`; `load_images(paths)`; `result = mapper.loop(images).primary` with `camera_to_world`
  (OpenCV axes, relative to the first view, up to global scale), `intrinsics`, `depth` (z-depth), `points`. `loopmap-export-colmap` CLI exports a COLMAP binary ZIP. `MemoryEfficientInference` via `mapper.model.memory_efficient_inference`.
- Owner-measured on the 4060: default INT8-quantised mode (`memory_efficient="auto"`) works: weights 1.82 GB, 2-frame 416x624 forward 3.5 s, peak 2.17 GB. FP32 mode runs out of memory. Use modest frame counts/resolutions.
- Weights file is 4.6 GB safetensors in the Hub repo. LoopMap code/weights are NEVER vendored or committed.
- Licence: all outputs are non-commercial research only; the licence also bars some end uses (see the repo LICENSE and AUP). Tag every produced layer `license_tag="noncommercial-research"`.

## Deliverables
1. `rhan/geometry/__init__.py`, `rhan/geometry/loopmap_backend.py`: `LoopMapBackend(GeometryBackend)` with config `LoopMapConfig(checkpoint=None, hub_id="facebook/loopmap", revision=<pinned by owner>, device="cuda",
   memory_efficient="auto", max_frames=8, max_side=624)`. Lazy import of `loopmap`. Converts the result into a `GeometryLayer` with provenance `RECONSTRUCTED` and the licence tag; recentres with `recenter`.
2. Failure behaviour: `loopmap` not importable / no CUDA / weights missing / out of memory -> `DependencyUnavailable` or a typed `GeometryError` with the exact fix ("pip install ... / run rhan doctor").
   It must NOT degrade to the synthetic backend. An explicit `allow_placeholder=True` may return a layer labelled `SYNTHETIC_PLACEHOLDER` and logs a warning; default False.
3. `rhan/geometry/checks.py`: `check_loopmap() -> dict` with keys `name, status ("ok"|"warn"|"fail"|"skip"), detail, fix`: python version, torch + CUDA, free VRAM, `loopmap` importable + version, weights reachable
   (local path or HF cache; never downloads), HF token PRESENT (boolean only, never the value), quantised mode selected.
4. `scripts/loopmap_probe.py`: loads N images from a folder, runs the backend, prints one JSON line {frames, size, seconds, peak_vram_mb, n_points, status}. Never prints secrets.
5. Wire-up note in `docs/dev/integration/INTEGRATION_WP03.md` (how `make_replay.py` selects the backend: `--geometry loopmap`).

## Tests (write first; CPU, no weights)
Backend with a FAKE `loopmap` module injected via `sys.modules` (returns known poses/points): layer conversion, provenance, licence tag, frame/side caps enforced, recentring. Missing module -> typed error (no fallback).
`allow_placeholder` labelling. `check_loopmap` statuses with monkeypatched environment. Secret sentinel never appears. A test that greps `rhan/geometry/` to prove `loopmap` is imported lazily only inside functions.
One OPTIONAL test marked `@pytest.mark.gpu_weights` (skipped unless env `RHAN_TEST_LOOPMAP_CKPT` is set) that runs the real probe on 2 frames - report its result separately in the handback.
