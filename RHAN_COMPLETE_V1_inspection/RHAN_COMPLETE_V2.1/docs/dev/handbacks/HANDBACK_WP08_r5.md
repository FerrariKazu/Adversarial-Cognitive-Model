# HANDBACK WP08 - AnyUp source fetch route (round 4)

- Commit: `fbad20f` on `rhan-exp`.
- Files: `rhan/encoders/upsample.py`, `pyproject.toml`, `tests/synthetic/test_w8_upsample.py`,
  `docs/LICENSE_AND_DATA_RIGHTS.md`.
- Change: removed the broken `anyup` extra (pinned commit has no setup.py/pyproject.toml). Added
  `fetch_anyup_source(cache_dir)` that downloads only the files `anyup/model.py` imports from
  commit-pinned raw URLs, verifies each file's SHA-256 against constants in the code, writes them
  atomically under `<cache>/anyup_src/anyup/...`, fails closed (`IntegrityError`) on mismatch, and
  refuses offline mode unless cached. `AnyUpAdapter.load()` inserts that directory at the front of
  `sys.path` only while importing `anyup.model`, then removes it. `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`/
  `HF_DATASETS_OFFLINE` are honoured.
- Attribution: AnyUp code by Thomas Wimmer, Prune Truong, Marie-Julie Rakotosaona, Michael Oechsle,
  Federico Tombari, Bernt Schiele and Jan Eric Lenssen (https://github.com/wimmerth/anyup at
  `1551eaa...`), CC-BY-4.0. Weights licence remains UNRESOLVED.
- Tests: `test_w8_upsample.py` (18 passed, 1 skipped). New tests cover hash mismatch, offline no-cache,
  `sys.path` restoration, and no fetch at import/construct. Real pinned source + real weights were loaded
  offline from a cached checkout and a forward pass produced `(1, 6, 32, 32)`.
- Not exercised in CI: live raw-URL download (network not available in CI); constants match the pinned
  checkout hashes.
- Open: none. The weights licence stays unresolved (B-005-style blocker).