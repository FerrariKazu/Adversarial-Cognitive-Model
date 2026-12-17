# Reusable Components

**Status:** HISTORICAL / IMPLEMENTATION DETAIL · **Version:** 1.0

Reuse means "the pattern or code can be adapted after test and interface review",
not "it satisfies the target contract".

| Component | Location | Reuse decision |
|---|---|---|
| Frozen DINOv2 ViT-B/14 loader | workbench `backend/features.py` | Reuse as the Wave 3 encoder baseline |
| Content-hash canonicalisation | workbench `backend/features.py`; V3.1 `structural.py` | Reuse semantics; extend to acquisition identity |
| Provenance trust/fallback | workbench `backend/provenance.py` | Reuse contract; add typed records |
| Order-invariant aggregation | workbench `backend/aggregation.py` | Reuse as baseline, not as RHAN inference |
| Logistic head | workbench `backend/model.py` | Reuse as baseline readout |
| AppTest harness | workbench `acceptance/tests/` | Reuse test pattern |
| V3.1 exact canonicalisation/gating | `research/rhan_v3_1_structural_evidence/src/structural.py` | Reuse as reference semantics for Wave 1 |
| Deterministic RNG discipline | research packages | Reuse seed/hash conventions |
| Manifest writer | `research/*/scripts/write_manifest.py` | Reuse SHA-256 manifest pattern |
| JSON result records | research `results/*.json` | Reuse versioned-record pattern |

Do not reuse `rhan_core/`, `rhan_im/`, or NXA neural loops as the target inference
core; they implement different hypotheses and lack the FL-RBPF contract.
