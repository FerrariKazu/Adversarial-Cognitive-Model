# 14 — Validation (Gates G0–G11)

See docs/SCIENTIFIC_GATES.md for full rules. Summary:

Rules: no default numbers; thresholds with declared origin; sequence-level uncertainty; sealed-test
look only; open blockers bind; metrics measured not typed.

Gates: G0 data/splits/rights/leakage; G1 encoder; G2 object repr; G3 reliability; G4 evidence
integration; G5 belief revision; G6 world model (blocked B-006); G7 active perception; G8 controller
(blocked B-010); G9 causal (blocked B-011,B-006); G10 integrated (stage1b_conformance now
evaluated; blocked B-001,B-009? see note); G11 open-set (proposed thresholds, unapproved).

Note: SCIENTIFIC_GATES.md still lists G10 requires B-001,B-009; the code (gates.py) has removed
them after promoting stage1b-v1. Docs may be stale.

Development-scope reports for all gates implemented. Sealed-test evaluation wired for G10 only.
No gate has passed on real data.
