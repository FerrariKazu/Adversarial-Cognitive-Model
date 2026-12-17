# MULMON_M2_PROTOCOL

## Objective

Extend the evaluated pretrained MulMON system with controlled RHAN evidence-management components: an append-only evidence ledger, deterministic replay under fixed RNG, and exact-duplicate-aware update control. Determine whether these can be added without changing MulMON predictions, and whether duplicate suppression is beneficial or harmful.

## Boundaries

- No neural training or checkpoint modification.
- No canonical RHAN architecture or ADR changes.
- No modification of M1 artifacts.
- No G5 holdout or R4f-C1 access.
- Work isolated under `MulMON_REPRODUCTION/`; root deliverables are evaluation artifacts only.
- Compatibility modifications limited to existing Python 3.10/torch 2.11 adaptations.

## Preliminary reconciliation (dataset and RNG)

- Supplied test split contains 200 scenes; train split contains 1500 scenes. The earlier 1,500 figure referred to the train partition. M1 used the complete supplied test partition (scenes 0..199), 10 views per scene.
- Dataset version: `clevr_mv` (`mulmon_datasets/clevr/clevr_mv/clevr_mv_test.json`), 200 test scenes, 10 views each.
- Checkpoint SHA256: `e472efb46b1c2377a6c5e60d899421a1a00ce9df5725128dfffbedf444d56ebd`.
- Source revision: `2175dcf5ec908d7ff4822b24eea3af1d70e7776a`.
- RNG: M1 uses a global seed (default 0) with `utils.set_random_seed`. Query reconstruction samples latents; exact replay requires fixed RNG state. Bounded repeatability check (3 seeds, 20 scenes) shows sequential_k5 query RMSE means 0.0435/0.0434/0.0437, i.e. stochastic variation does not change conclusions.

## M2-A: Original MulMON baseline

Reuse M1 sequential evaluation under frozen conditions (1/2/3/5 distinct views), identical query views and scene population. Reference: `MULMON_M1_RESULTS.json`.

## M2-B: Passive evidence ledger

External append-only ledger recording, per observation:
- Evidence ID, source scene ID, source view ID, input hash, viewpoint metadata, timestamp/frame index, model checkpoint hash, preprocessing version, observation order, state-before ref, state-after ref, RNG state ref, update result metadata, status (received/processed/duplicated/skipped/rejected).
Ledger does not alter MulMON inputs, inference order, latent updates, or sampling.

## Prediction-invariance test

Compare original MulMON vs MulMON with passive ledger on identical inputs/order/checkpoint/preprocessing/RNG. Max abs state diff and max abs query recon diff recorded. Passive ledger is invalid if nonzero.

## M2-C: Exact-duplicate-aware update control

External deterministic duplicate detector using exact normalized input hashes (no semantic similarity/cosine threshold). On duplicate receipt: preserve receipt, reference original evidence, mark duplicate, record processed/skipped, retain provenance.

Compare:
A. Original MulMON (all processed)
B. Passive ledger (all processed)
C. Exact-duplicate suppression (skip duplicates)
D. Repeated observations processed normally

Episodes: distinct5, repeated5, mixed_dup_early, mixed_dup_late, mixed_dup_interleaved. Record distinct count and total attempts separately.

## Evaluation

Primary: query reconstruction RMSE, query segmentation mIoU, paired scene-level differences. Secondary: latent-state changes, duplicate detection accuracy, updates processed, evidence records retained, replay consistency, resource overhead. Report separately for distinct5, repeated5, mixed. Use scene-level bootstrap CIs (10,000 resamples), account for stochastic sampling.

## Key research questions

1. Can append-only ledger preserve provenance without changing predictions?
2. Can MulMON states be restored/replayed under controlled RNG?
3. Does duplicate suppression prevent unnecessary updates?
4. Do repeated observations provide refinement despite no new info?
5. Do duplicates interfere with later distinct integration?
6. Can RHAN distinguish information acquisition vs optimization steps?
7. What is needed before quality/uncertainty-aware admission?

## Claim boundaries

Distinguish evidence retention, provenance tracking, exact duplicate identification, duplicate-update suppression (implemented) from semantic redundancy detection, complementarity estimation, contradiction detection, recurrent belief revision (not implemented). Do not claim passive ledger improves perception.
