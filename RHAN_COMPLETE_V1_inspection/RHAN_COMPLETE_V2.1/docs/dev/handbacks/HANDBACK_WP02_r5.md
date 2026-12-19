# HANDBACK WP02 - checker known-class object claim (round 4)

- Commit: `e9c43f1` on `rhan-exp`.
- Files: `rhan/converse/checker.py`, `tests/synthetic/test_converse.py`.
- Change: added `_OBJECT_CLASS_REF_RE` and a check that a known class named as the object
  (`is a/the X`, `looks like X`, `accepted X`, `identified X`) must equal the accepted class,
  otherwise `wrong class: X`. ABSTAIN/REQUEST_EVIDENCE allow any listed candidate; a class
  mentioned only as an alternative (`not the banana`, `rather than ...`) is not flagged. Existing
  checks (unknown class/part name, decision wording, numbers, caps) are unchanged. `test_class_name_checks`
  still passes.
- Tests: `test_converse.py` (all pass), including the new
  `test_known_class_object_claim_must_match_accepted_class`.
- Qwen eval (CPU, pinned revision): Qwen2.5-0.5B-Instruct pass-unchanged 113/150 = 0.753
  (fallback 37/150). No Nanbeige download performed.
- Not exercised: real model quality beyond the reported number; no threshold claimed (report only).
- Open: none. Nanbeige eval waits for the Qwen number, which now exists.