# INTEGRATION_WP03 - LoopMap geometry backend

## make_replay.py
Select the backend with `--geometry`:
- `loopmap:DIR` -> `LoopMapBackend(image_dir=DIR)` (runs LoopMap reconstruction)
- other values unchanged: `none`, `synthetic`, `ply:PATH`, `colmap:DIR`.

## Registry / config
No registry change required (geometry backends are CLI-selected, not config-gated). `LoopMapConfig` lives in `rhan/geometry/loopmap_backend.py`.

## Licence
LoopMap outputs are noncommercial research only; every layer carries
`license_tag="noncommercial-research"` and provenance `RECONSTRUCTED`.

## Doctor
`check_loopmap()` in `rhan/geometry/checks.py` reports python/torch/CUDA/VRAM/loopmap/weights/HF-token status.