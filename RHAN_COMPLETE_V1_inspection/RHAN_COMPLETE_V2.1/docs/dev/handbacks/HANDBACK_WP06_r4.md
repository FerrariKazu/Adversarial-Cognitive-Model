# HANDBACK WP06 r4 - Looped world model, play sampler, latent planner

Commit: `cfd22ba` (review round 3 fixes).

## Files changed
- `rhan/world_model/latent_planner.py`: planner bias fixed and limits documented.
- `rhan/world_model/modelset.py`: `predictor_kind` uses lazy-import `isinstance(self.cfg,
  LoopedPredictorConfig)` instead of comparing `type(cfg).__name__`.
- `tests/synthetic/test_w6_looped.py`: added planner-budget stability test and a subclass
  `isinstance` test; old-`world_set.json` test now also asserts the missing field and loaded kind.

## Review changes addressed
1. **Planner bias**: shooting stops when the predictor-call budget is exhausted (`budget_exhausted`
   breaks the shoot loop; no further shoots). Each candidate sequence is scored on the prefix that
   was actually evaluated: `total_gain` and `spent` both cover exactly the evaluated prefix
   (`evaluated` list), never truncated gain divided by full-sequence cost. New test sets
   `max_predictor_calls=1` and compares `n_shoot=2` vs `n_shoot=50`; chosen action sequence is
   identical.
2. **Honest docstring**: states plainly that later steps append predictions to the ORIGINAL view
   and score gains with the original belief (no belief update with predicted logits, contrary to
   the WP06 design), so gains add up without diminishing returns; surrogate observations copy the
   last history quality (fixed fallback 0.75 when history is empty), not a re-estimated quality;
   budget exhaustion stops shooting and scoring uses the evaluated prefix only.
3. **`predictor_kind`**: lazy import + `isinstance`. Test uses a `LoopedPredictorConfig` subclass
   (class-name guess would return `"world_model"`). Old `world_set.json` without the field still
   loads as `WorldModel` and reports `predictor_kind == "world_model"`.

## Unchanged (approved)
Per-sample `UncertaintyExit` and gather, single `"z"` key, sibling `nn.Module`, state_dict + config
JSON with `weights_only=True`, TRAIN-only play-sampler verification, `max_predictor_calls` counted
into `EpisodeResult.predictor_calls`.

## Tests run
- Focused run together with WP08/WP02 tests:
  `python3 -m pytest -q tests/unit/test_features.py::test_dinov3_and_vjepa_refuse_without_licence_review tests/synthetic/test_w8_bench.py tests/synthetic/test_w8_upsample.py tests/synthetic/test_w6_looped.py tests/synthetic/test_converse.py`
  -> 59 passed, 1 skipped (AnyUp signature; `anyup` absent).
- `tests/unit` (excluding `test_spawn*`, two-GPU tests) -> all passed except the 2 manifest tests
  (manifest regenerated last).
- `tests/synthetic` full -> 3 pre-existing CUDA/CPU device-mismatch failures
  (`test_w1_representations.py` x2, `test_w2_reliability.py` x1) in untouched files; no WP06 failure.

## Not exercised
- No real-data training or real weights; fixtures are synthetic tensors/simulator.
- S12 remains an extension stage, not wired into `configs.py`/`registry.py` (for Claude).
- GRU looped variant still rejected by config.

## Licences
No new dependency, model, dataset or vendored file for WP06.

## Open questions
None blocking. S12 wiring/readiness remains for Claude.
