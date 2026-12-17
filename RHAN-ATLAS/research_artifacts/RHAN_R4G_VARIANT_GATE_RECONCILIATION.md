# RHAN_R4G_VARIANT_GATE_RECONCILIATION

## Gate definitions

- G1 independent advantage: mean paired delta mAP > 0 with all 3 seed CIs excluding zero on the positive side.
- G2 semantic preservation: independent balanced accuracy >= B0 (0.9184) - 0.05 = 0.8684.
- G3 unique evidence: independent local-part query mAP >= B0 (0.9141) - 0.01 = 0.9041.
- G4 no collapse: effective rank > 8 and min variance > 1e-8.
- G5 multi-view: every seed multi-view vs single-view CI low > 0.
- G6 engineering: training <= 900 s/run, inference <= 1.5x B no-canvas, measured peak resources.

## Reconciled outcomes

| Variant | G1 | G2 | G3 | G4 | G5 | G6 training | G6 inference | G6 peaks | Overall |
|---|---|---|---|---|---|---|---|---|---|
| B0_frozen | baseline | PASS 0.9184 | PASS 0.9141 | PASS 34.10 | n/a | n/a | n/a | n/a | baseline only |
| B1_no_canvas | no independent data | not evaluated | not evaluated | PASS 37.55 | n/a | n/a | n/a | n/a | not candidate |
| B2_semantic | FAIL -0.1429 | PASS 0.9275 | FAIL 0.7211 | FAIL 5.40 | FAIL 0/3 | PASS 229-244s | FAIL 1.63x | not verified | FAIL |
| B3_instance | FAIL -0.1579 | PASS 0.9179 | FAIL 0.7117 | FAIL 5.22 | FAIL 0/3 | PASS 236-318s | FAIL 1.63x | not verified | FAIL |
| B4_copypaste | FAIL -0.0755 | FAIL 0.8345 | FAIL 0.8271 | PASS 20.16 | FAIL 2/3 | PASS 662-731s | FAIL 1.63x | not verified | FAIL |

## Notes

- B2/B3 semantic probe passes but unique evidence fails badly; adding instance binding does not preserve local detail.
- B4 is the only learned variant that avoids collapse and improves over B3 (+0.0763, +0.1088, +0.0618 mAP, all CIs > 0), but it still loses 0.0755 mAP to B0 and fails semantic/unique/multi-view/engineering gates.
- Multi-view vs single-view is a query-side ablation, not a full single-view retrieval baseline.
- Peak GPU/RAM cannot be marked PASS: `RHAN_R4G_RESOURCE_PROFILE.json` measured 0.44 GB for the aggregator only; full training/inference peaks were not profiled.
- B1 has no independent result and therefore cannot be compared on the independent population.
- NO_CANDIDATE remains justified because all candidate variants fail G1 and no variant passes all gates.
