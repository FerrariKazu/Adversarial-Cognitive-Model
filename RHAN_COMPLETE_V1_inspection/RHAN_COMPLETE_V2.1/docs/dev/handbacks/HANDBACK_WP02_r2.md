# HANDBACK WP02 r2 - Conversation layer (review fixes)

## Files changed
- `rhan/converse/` package (new, untracked): `__init__.py`, `__main__.py`, `checker.py`, `cli.py`, `facts.py`, `models.py`, `session.py`.
- `docs/dev/designs/WP02_design.md` - review updates (decision consistency, caveat, next-step table, class-name deny patterns, digit normalisation, output caps).
- `scripts/make_manifest.py` - added `converse` package to inventory.
- `IMPLEMENTATION_MANIFEST.md`, `MANIFEST.sha256` - regenerated (391 files).

## Public API
Unchanged from WP02: `Facts`, `build_facts`, `CheckResult`, `check_reply`, `ChatModel`, `ScriptedChatModel`, `HFChatAdapter`, `LlamaCppChatAdapter`, `ConversationSession`, `Turn`.

## Tests
- `tests/unit/test_manifest.py` - all passed after regeneration.
- No dedicated converse unit tests yet (optional eval harness not added).

## Not exercised
- Chat models not run against real weights (open-weights only behind adapters).
- `rhan/converse/eval.py` (30 questions x 5 decisions) not added.

## Pre-existing failures (not caused by this WP)
- Same as WP01 (export, preflight wording, scripts listing, spawn/multi-GPU).

## Open questions
None.