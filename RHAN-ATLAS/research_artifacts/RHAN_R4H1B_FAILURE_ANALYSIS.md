# R4h1b Failure Analysis

## Primary failure mode: exposure (BLOCKED_BY_EXPOSURE)

The annotated banana subset cannot support an independent evaluation population.

### Exact-identity overlap
All 100 annotated banana reference sequences appear in `G5_HOLDOUT_EXPOSURE_LEDGER.json`
(`union_sequence_count = 1019`, covering the entire reference acquisition) and are
classified `DEVELOPMENT_EXPLORATORY` in `G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json`.
They are also present in committed acquisitions and materialized data trees.

### Group-identity overlap
Of the 15 first-token groups among the 100 banana sequences, 14 overlap groups used
by at least one previously exposed population (stage-1C consumed mappings, R4e/R4f-B
manifests, R4g partitions, R4g independent selection/acquisition, G5 reservation).
Only group `47` is absent from all other R4 banana manifests.

### Why group `47` does not rescue eligibility
Its 5 sequences (`47_2639_7273`, `47_2641_7275`, `47_2647_7281`, `47_2650_7284`,
`47_2652_7286`) are still exact members of the exposure ledger, so they remain
development-exploratory by exact identity. Group-level cleanliness cannot override
exact exposure.

### Secondary observations (not blocking by themselves)
- Viewpoint diversity exists: 100/100 sequences have at least one pair >= 30°.
- Consecutive frames are near-duplicates (99.53% of consecutive pairs < 10°), so
  naive splits are unsuitable; pose-based selection is required.
- Mask fractions are small (median 0.0406) but usable.
- Baselines C/D/F are mathematically identical (max similarity), so method
  discrimination would be limited even if data were available.

### Consequence
No independent, viewpoint-separated sequential evidence experiment can be run on the
existing annotated banana subset without acquiring a new, unexposed population (which
is prohibited by the hard boundaries). A subsequent RHAN state-update experiment is
not justified by this data.

### Recommended next step
Acquire or reserve a genuinely unexposed CO3D population with official masks and camera
metadata, or accept that the current evidence cannot support independent validation.
Do not reuse exposed reference sequences under a different label.
