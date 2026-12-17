# RHAN-ATLAS — R4f object-independence audit

Generated: 2026-12-02T15:36:38.465518+00:00

Manifest-level only. No sealed replication images, masks, features or
annotations were opened. Physical-object identity is proxied by the first
token of the CO3D sequence name, cross-checked against the content-level
pHash+ORB duplicate audit.

## 1. Method

- Source manifest: `RHAN_R4E_B_DATA_MANIFESTS.json`.
- Content audit: `RHAN_R4E_B_CONTENT_DUPLICATE_AUDIT.json`.
- Consumed populations: `research/stage1c_final_readiness_v1/final_acquisition_manifest.csv`
  and `research/stage1c_authorization_closure_v1/physical_shard_mapping.csv`.
- Physical-object identifiers are not exposed by CO3D annotations; the first
  token of the sequence name is used as the object/scene group proxy.
- G5 holdout reservation sequence ids are not exposed at manifest level and
  were not audited.

## 2. Per-category effective counts

| category | train seqs | MS seqs | repl seqs | distinct first-tokens (combined) | max seqs/token | content-confirmed dup seqs |
|---|---:|---:|---:|---:|---:|---:|
| apple | 10 | 5 | 5 | 14 | 3 | 0 |
| banana | 10 | 5 | 5 | 11 | 3 | 0 |
| bottle | 10 | 5 | 5 | 12 | 4 | 0 |
| bowl | 10 | 5 | 5 | 2 | 14 | 0 |
| cake | 10 | 5 | 5 | 16 | 3 | 0 |
| cup | 10 | 5 | 5 | 13 | 3 | 0 |
| donut | 10 | 5 | 5 | 16 | 3 | 0 |
| orange | 10 | 5 | 5 | 18 | 2 | 0 |
| sandwich | 10 | 5 | 5 | 15 | 3 | 0 |
| vase | 10 | 5 | 5 | 17 | 3 | 0 |

## 3. Cross-partition first-token overlap

- `apple`: {'train_vs_model_selection': ['350'], 'train_vs_replication': ['589', '606']}
  - train: 589_88111_174224 (token 589)
  - train: 350_36672_68063 (token 350)
  - train: 606_94860_190637 (token 606)
  - train: 350_36623_66857 (token 350)
  - model_selection: 350_36691_68250 (token 350)
  - replication: 589_88417_176250 (token 589)
  - replication: 589_88289_175266 (token 589)
  - replication: 606_94899_190832 (token 606)
- `banana`: {'train_vs_model_selection': ['436', '589', '612'], 'train_vs_replication': ['434', '436', '577', '612'], 'model_selection_vs_replication': ['436', '612']}
  - train: 577_85143_168651 (token 577)
  - train: 589_88437_176469 (token 589)
  - train: 436_62198_122772 (token 436)
  - train: 612_97766_196580 (token 612)
  - train: 434_61741_121724 (token 434)
  - model_selection: 589_88559_177355 (token 589)
  - model_selection: 436_62174_122632 (token 436)
  - model_selection: 612_97770_196578 (token 612)
  - replication: 434_61659_121070 (token 434)
  - replication: 436_62141_122330 (token 436)
  - replication: 434_61760_121909 (token 434)
  - replication: 612_97771_196568 (token 612)
  - replication: 577_84973_167967 (token 577)
- `bottle`: {'train_vs_model_selection': ['579', '614'], 'train_vs_replication': ['46', '581']}
  - train: 581_86305_171336 (token 581)
  - train: 614_98710_198518 (token 614)
  - train: 581_86259_171237 (token 581)
  - train: 581_86126_170482 (token 581)
  - train: 579_85898_170152 (token 579)
  - train: 46_2487_7392 (token 46)
  - model_selection: 614_98712_198526 (token 614)
  - model_selection: 579_85869_170127 (token 579)
  - model_selection: 579_85957_170333 (token 579)
  - replication: 46_2527_7458 (token 46)
  - replication: 581_86196_170714 (token 581)
  - replication: 46_2490_7396 (token 46)
- `bowl`: {'train_vs_model_selection': ['69', '70'], 'train_vs_replication': ['69', '70'], 'model_selection_vs_replication': ['69', '70']}
  - train: 69_5698_13110 (token 69)
  - train: 70_6098_13927 (token 70)
  - train: 70_6257_14134 (token 70)
  - train: 70_6235_14112 (token 70)
  - train: 69_5648_13035 (token 69)
  - train: 70_6217_14093 (token 70)
  - train: 69_5665_13054 (token 69)
  - train: 70_5918_13733 (token 70)
  - train: 70_6039_13862 (token 70)
  - train: 70_6014_13836 (token 70)
  - model_selection: 70_5935_13752 (token 70)
  - model_selection: 69_5583_12959 (token 69)
  - model_selection: 70_6037_13860 (token 70)
  - model_selection: 70_6155_14016 (token 70)
  - model_selection: 69_5482_12843 (token 69)
  - replication: 70_5755_13237 (token 70)
  - replication: 70_5796_13368 (token 70)
  - replication: 69_5706_13124 (token 69)
  - replication: 70_6026_13848 (token 70)
  - replication: 70_5957_13774 (token 70)
- `cake`: {'train_vs_model_selection': ['407', '420'], 'train_vs_replication': ['407', '620'], 'model_selection_vs_replication': ['407']}
  - train: 620_101103_202699 (token 620)
  - train: 407_54920_106132 (token 407)
  - train: 420_58336_112942 (token 420)
  - model_selection: 420_58304_112833 (token 420)
  - model_selection: 407_55081_106812 (token 407)
  - replication: 407_55096_106827 (token 407)
  - replication: 620_101330_203182 (token 620)
- `cup`: {'train_vs_model_selection': ['604', '612'], 'train_vs_replication': ['610', '620']}
  - train: 620_101033_202210 (token 620)
  - train: 610_97170_195041 (token 610)
  - train: 612_97580_195864 (token 612)
  - train: 604_94061_188196 (token 604)
  - model_selection: 604_93840_187254 (token 604)
  - model_selection: 612_97531_195748 (token 612)
  - model_selection: 612_97619_195942 (token 612)
  - replication: 620_101040_202348 (token 620)
  - replication: 610_96953_194322 (token 610)
  - replication: 610_96964_194438 (token 610)
- `donut`: {'train_vs_model_selection': ['374'], 'train_vs_replication': ['369']}
  - train: 374_41902_83675 (token 374)
  - train: 369_40220_78811 (token 369)
  - train: 369_40265_78962 (token 369)
  - model_selection: 374_42069_84146 (token 374)
  - replication: 369_40269_79095 (token 369)
- `orange`: {'train_vs_model_selection': ['387'], 'train_vs_replication': ['391']}
  - train: 391_47120_93795 (token 391)
  - train: 387_46837_93181 (token 387)
  - model_selection: 387_46499_92716 (token 387)
  - replication: 391_46890_93282 (token 391)
- `sandwich`: {'train_vs_model_selection': ['369', '378'], 'train_vs_replication': ['369', '426'], 'model_selection_vs_replication': ['369', '373']}
  - train: 426_59692_115671 (token 426)
  - train: 378_44216_88152 (token 378)
  - train: 369_40282_79373 (token 369)
  - model_selection: 373_41594_83058 (token 373)
  - model_selection: 378_44147_88115 (token 378)
  - model_selection: 369_40204_78580 (token 369)
  - replication: 369_40233_78847 (token 369)
  - replication: 373_41363_82597 (token 373)
  - replication: 426_59798_116459 (token 426)
- `vase`: {'train_vs_model_selection': ['398'], 'train_vs_replication': ['398'], 'model_selection_vs_replication': ['398']}
  - train: 398_50562_99253 (token 398)
  - model_selection: 398_50735_99550 (token 398)
  - replication: 398_50614_99292 (token 398)

## 4. Replication independence verdict

- COMPROMISED: at least one first-token is shared between the replication partition and a development partition
  - {'category': 'apple', 'shared_with_train': ['589', '606'], 'shared_with_ms': []}
  - {'category': 'banana', 'shared_with_train': ['434', '436', '577', '612'], 'shared_with_ms': ['436', '612']}
  - {'category': 'bottle', 'shared_with_train': ['46', '581'], 'shared_with_ms': []}
  - {'category': 'bowl', 'shared_with_train': ['69', '70'], 'shared_with_ms': ['69', '70']}
  - {'category': 'cake', 'shared_with_train': ['407', '620'], 'shared_with_ms': ['407']}
  - {'category': 'cup', 'shared_with_train': ['610', '620'], 'shared_with_ms': []}
  - {'category': 'donut', 'shared_with_train': ['369'], 'shared_with_ms': []}
  - {'category': 'orange', 'shared_with_train': ['391'], 'shared_with_ms': []}
  - {'category': 'sandwich', 'shared_with_train': ['369', '426'], 'shared_with_ms': ['369', '373']}
  - {'category': 'vase', 'shared_with_train': ['398'], 'shared_with_ms': ['398']}

## 5. Consumed-population overlap

First-token overlap with the stage1c consumed population (expected, since
those populations are excluded from R4e-B by construction):

- `apple`: ['210', '506', '523']
- `banana`: ['434', '436', '438']
- `bottle`: ['38', '579', '581', '589']
- `bowl`: ['69', '70']
- `cake`: ['373', '420']
- `cup`: ['31', '34']
- `donut`: ['368', '378']
- `orange`: ['339', '378', '387', '393', '395', '43']
- `sandwich`: ['369']
- `vase`: ['396']

## 6. Content-level duplicate audit (inherited)

- Pairs checked: 1050.
- Geometry-confirmed duplicates: 10.
- pHash-band review pairs: 48.
- Confirmed duplicates are concentrated in `bowl` (3 duplicate groups,
  9 effective independent objects out of 15 sequences).

## 7. Interpretation

- Sequence count is not physical-object count. Effective independent
  observations must be reported per physical-object group.
- The first-token proxy is coarse for `bowl` (4 groups for 703 sequences)
  and may merge distinct objects or split one object across tokens; it is
  an upper bound, not a ground-truth object id.
- The next research population must be divided by known physical-object
  groups wherever identifiers permit, and the replication partition must
  be re-audited before any candidate is frozen.

## 8. Boundaries honoured

- Sealed replication images/annotations not opened.
- G5 holdout plaintext not accessed.
- Detector, G5 margin/alpha, R3c, ADR-016, Option B, S-02/S-09 untouched.
- No Git commits.

