# HANDBACK WP03 r2 - LoopMap geometry backend + environment check (review fixes)

## Files changed
- `rhan/geometry/loopmap_backend.py` - module-level `load_image_sequence`, colours from input images, fixed-seed downsample to 20000, revision resolution, OOM/loader-only conversion, cameras metadata.
- `rhan/geometry/checks.py` - `mem_get_info` in check, CPU warn, skip when missing.
- `rhan/replay/geometry.py` - optional `cameras` field on `GeometryLayer`; `recenter` transforms cameras.
- `tests/unit/test_loopmap.py` - updated to real signatures; 10 passed, 1 skipped.

## Public API
Unchanged from WP03.

## Tests
Command: `python3 -m pytest tests/unit/test_loopmap.py -q -p no:cacheprovider`
Result: 10 passed, 1 skipped (optional GPU).
Identity hash (default `RunConfig`): `11b15c29bc4016d4` (unchanged).

## Not exercised
- No LoopMap weights available; backend unexercised against real weights.
- `check_loopmap` reports `skip` for missing loopmap on this machine.

## Pre-existing failures (not caused by this WP)
- Same as WP01.

## Open questions
- Owner to pin the LoopMap revision and provide image folder for the probe.