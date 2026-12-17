# RHAN-ATLAS R4g Results

Decision: **NO_CANDIDATE**

## What was executed

- Object masks acquired from official CO3D archives for the 196 existing development/model-selection sequences and a fresh 45-sequence group-disjoint population.
- Frozen DINOv2 ViT-B/14 (hash verified) 4-view cache at 518 px (37x37x768).
- Trained B2/B3/B4 on the 100-sequence training partition for 3 seeds; B0/B1 require no training.
- Evaluation: within-category cross-frame sequence-level retrieval, semantic probe, cross-view consistency, unique-evidence probe, reliability and collapse diagnostics; 10,000-resample sequence-level paired bootstrap.

## Primary endpoint (mAP, mean over seeds)

| variant | dev_ms mAP | dev_ms R@1 | independent mAP | independent R@1 | independent R@5 |
|---|---|---|---|---|---|
| B0_frozen | 0.971 | 0.994 | 0.951 | 0.989 | 0.991 |
| B1_no_canvas | 0.975 | 0.993 | n/a | n/a | n/a |
| B2_semantic | 0.788 | 0.919 | 0.808 | 0.934 | 0.973 |
| B3_instance | 0.790 | 0.917 | 0.793 | 0.920 | 0.971 |
| B4_copypaste | 0.906 | 0.971 | 0.875 | 0.967 | 0.988 |

## Paired differences vs B0 (independent)

| variant | seed | delta mAP | 95% CI low | 95% CI high | n sequences |
|---|---|---|---|---|---|
| B2_semantic | 20261210 | -0.1408 | -0.1811 | -0.1029 | 45 |
| B2_semantic | 20261211 | -0.1405 | -0.1829 | -0.1016 | 45 |
| B2_semantic | 20261212 | -0.1473 | -0.1910 | -0.1071 | 45 |
| B3_instance | 20261210 | -0.1651 | -0.2069 | -0.1264 | 45 |
| B3_instance | 20261211 | -0.1609 | -0.2033 | -0.1211 | 45 |
| B3_instance | 20261212 | -0.1476 | -0.1917 | -0.1078 | 45 |
| B4_copypaste | 20261210 | -0.0888 | -0.1274 | -0.0531 | 45 |
| B4_copypaste | 20261211 | -0.0521 | -0.0826 | -0.0253 | 45 |
| B4_copypaste | 20261212 | -0.0857 | -0.1221 | -0.0524 | 45 |

## Component effects (independent, paired sequence bootstrap)

- B2_semantic multi-view minus single-view (seed 20261210): +0.0122 CI [-0.0012, +0.0251]
- B2_semantic multi-view minus single-view (seed 20261211): +0.0038 CI [-0.0081, +0.0152]
- B2_semantic multi-view minus single-view (seed 20261212): +0.0044 CI [-0.0059, +0.0145]
- B3_instance multi-view minus single-view (seed 20261210): +0.0069 CI [-0.0070, +0.0205]
- B3_instance multi-view minus single-view (seed 20261211): +0.0127 CI [-0.0004, +0.0255]
- B3_instance multi-view minus single-view (seed 20261212): +0.0085 CI [-0.0035, +0.0207]
- B4_copypaste multi-view minus single-view (seed 20261210): +0.0047 CI [-0.0009, +0.0104]
- B4_copypaste multi-view minus single-view (seed 20261211): +0.0115 CI [+0.0052, +0.0187]
- B4_copypaste multi-view minus single-view (seed 20261212): +0.0055 CI [+0.0010, +0.0104]
- B4 copy-paste minus B3 (seed 20261210): +0.0763 CI [+0.0334, +0.1213]
- B4 copy-paste minus B3 (seed 20261211): +0.1088 CI [+0.0636, +0.1562]
- B4 copy-paste minus B3 (seed 20261212): +0.0618 CI [+0.0122, +0.1135]

## Ceiling note

Frozen DINOv2 already reaches mAP 0.951 / R@1 0.989 on the independent population, so the primary endpoint is close to saturated; the approximate minimum detectable effect is ~0.008 mAP. The learned heads are not within that range of the baseline (all deltas <= -0.052).

## Secondary endpoints (independent, mean over seeds)

| variant | single-view mAP | local-part query mAP | probe balanced acc | effective rank | global consistency |
|---|---|---|---|---|---|
| B0_frozen | 0.950 | 0.914 | 0.918 | 34.10 | 0.965 |
| B1_no_canvas | n/a | n/a | n/a | n/a | n/a |
| B2_semantic | 0.801 | 0.721 | 0.927 | 5.40 | 0.990 |
| B3_instance | 0.784 | 0.712 | 0.918 | 5.22 | 0.991 |
| B4_copypaste | 0.868 | 0.827 | 0.834 | 20.16 | 0.938 |

## Engineering

- Backbone 17.77 ms/image; aggregator 1.46 ms/frame; end-to-end 72.54 ms/frame (1.63x the R4f no-canvas reference).
- Training per run: B2_semantic/seed20261210=238s, B2_semantic/seed20261211=244s, B2_semantic/seed20261212=229s, B3_instance/seed20261210=236s, B3_instance/seed20261211=318s, B3_instance/seed20261212=288s, B4_copypaste/seed20261210=731s, B4_copypaste/seed20261211=668s, B4_copypaste/seed20261212=662s
- Parameters: {'B2_semantic': 1184256, 'B3_instance': 1414016, 'B4_copypaste': 1414016}

## Claim status

- Specified: protocol frozen before training.
- Implemented: mask-supervised aggregator, SIGReg, LeJEPA alignment, instance binding, copy-paste.
- Functionally verified: unit and leakage tests.
- Experimentally demonstrated: only the metrics above, on the stated populations.
- Generalized: nothing; CO3D 10-category scope only.

## What the results do not establish

- Independent physical-instance identity (CO3D sequence identity is used as a proxy).
- Any 3-D/cross-camera correspondence.
- That reconstruction improvement implies object understanding.
- That the frozen-backbone adaptation reproduces LeJEPA's jointly trained results.
