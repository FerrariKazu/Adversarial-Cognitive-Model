# MULMON_M2_DUPLICATE_ANALYSIS

## Exact duplicate detection

- Method: exact normalized input hash (image + viewpoint). No semantic similarity or cosine threshold.
- Accuracy: 1.00 (5000 checks across episodes).

## Effect of duplicate suppression

- repeated5: suppressing duplicates leaves only 1 update; query RMSE worsens from 0.0523 to 0.0671 (Δ +0.0681, 95% CI +0.0565 to +0.0823); mIoU worsens from 0.7147 to 0.6432 (Δ -0.0716, CI -0.0836 to -0.0602). Repeated processing provides beneficial refinement despite no new visual information.
- mixed_dup_interleaved: suppression gives small but significant harm (RMSE +0.0020, CI +0.0010 to +0.0031; mIoU -0.0054, CI -0.0107 to -0.0003).
- mixed_dup_early/mixed_dup_late: suppression CIs contain zero (no significant effect).
- distinct5: no duplicates; suppression identical to passive.

## Interference question

- Processing duplicates does not interfere with integration of later distinct observations in the mixed episodes tested (suppression does not improve; early/late mixed show no significant benefit from skipping). In interleaved case, suppression slightly harms.

## Optimization vs information

- MulMON's recurrent refinement gains from additional update steps even with identical input. RHAN must distinguish information acquisition (new evidence) from optimization steps (repeated refinement). Duplicate suppression prevents unnecessary updates but removes beneficial refinement; a quality-aware policy needs more than exact duplicate detection.

## Claim boundaries

- Exact duplicate identification and duplicate-update suppression are implemented.
- Semantic redundancy detection, complementarity estimation, contradiction detection, and recurrent belief revision are not implemented and not demonstrated.
