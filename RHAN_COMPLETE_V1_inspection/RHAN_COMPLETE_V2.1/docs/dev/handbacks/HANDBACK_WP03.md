# HANDBACK WP03 - LoopMap geometry backend + environment check

## Files added
- `rhan/geometry/__init__.py` - exports `LoopMapBackend`, `LoopMapConfig`, error classes, `check_loopmap`
- `rhan/geometry/loopmap_backend.py` - `LoopMapBackend(GeometryBackend)`, `LoopMapConfig`, `LoopMapError`/`LoopMapUnavailable`/`LoopMapFailure`
- `rhan/geometry/checks.py` - `check_loopmap()`
- `scripts/loopmap_probe.py` - probe CLI
- `tests/unit/test_loopmap.py` - 9 tests (1 skipped optional GPU)
- `docs/dev/integration/INTEGRATION_WP03.md`
- `docs/dev/handbacks/HANDBACK_WP03.md`

## Files changed
- `rhan/replay/geometry.py` - added `license_tag` field to `GeometryLayer` (default `""`), propagated in `downsample`/`recenter`
- `scripts/make_replay.py` - `loopmap:DIR` geometry selection
- `scripts/make_manifest.py` - added `geometry` package to replay inventory
- `pyproject.toml` - registered `gpu_weights` marker
- `IMPLEMENTATION_MANIFEST.md`, `MANIFEST.sha256` - regenerated (372 files)

## Public API
- `LoopMapBackend(images=None, config=None, *, image_dir=None, ...)`; `LoopMapBackend.layer()` -> `GeometryLayer` (RECONSTRUCTED, license_tag noncommercial-research), recentred
- `LoopMapConfig(checkpoint=None, hub_id="facebook/loopmap", revision="", device="cuda", memory_efficient="auto", max_frames=8, max_side=624, allow_placeholder=False, ...)`
- `check_loopmap()` -> `{name, status, detail, fix}`
- Failures raise `LoopMapUnavailable`/`LoopMapFailure` (both subclass `DependencyUnavailable` and `GeometryError`); no silent fallback unless `allow_placeholder=True`

## Config fields / defaults
See above; defaults reproduce no-LoopMap behaviour (backend not selected unless `--geometry loopmap:DIR`).

## Tests
Command: `python3 -m pytest tests/unit/test_loopmap.py -q -p no:cacheprovider`
Result: 9 passed, 1 skipped (optional GPU). Full unit+invariants (excluding pre-existing spawn/CUDA multi-process tests): all pass.

## Not exercised
- No LoopMap weights available; backend unexercised against real weights (NOT exercised against real weights).
- check_loopmap reports `skip` for missing loopmap on this machine.
- Probe not run on real data.

## Licences
LoopMap: FAIR Noncommercial Research License (gated); outputs noncommercial research only. No weights vendored.

## Known limitations
- `revision` not enforced at load time (follows LoopMap API which takes hub_id + device); stored for provenance/checks.
- Side-cap resize is best-effort (PIL); falls back to original path on failure.
- `allow_placeholder` returns a synthetic layer labelled SYNTHETIC_PLACEHOLDER.

## Open questions
- Owner to pin the LoopMap revision and provide image folder for the probe.