# R4h1b Population Audit (Banana-Only)

## Summary
- Sequences audited: 100
- Eligible (independent): 0
- Excluded: 100
- Eligibility rate: 0.0000

## Group-level reconciliation
- Reference banana groups (15): 12, 39, 41, 434, 436, 438, 45, 47, 49, 51, 575, 577, 581, 586, 589
- Groups overlapping exposed populations (14): 12, 39, 41, 434, 436, 438, 45, 49, 51, 575, 577, 581, 586, 589
- Groups not found in exposed populations (1): 47

## Exclusion reason counts
- exact_sequence_in_exposure_or_consumption_ledger: 100
- first_token_group_overlaps_previously_exposed_population: 95

## Sources checked
- R4g partitions: 241 exact sequences, 21 banana groups
- R4g independent selection: 45 exact sequences, 5 banana groups
- R4g independent acquisition: 45 exact sequences, 5 banana groups
- R4e manifest: 150 exact sequences, 10 banana groups
- R4f-B manifest: 91 exact sequences, 10 banana groups
- stage-1C consumed mapping: 499 exact sequences, 7 banana groups
- G5 holdout reservation: 316 exact sequences, 14 banana groups
- G5 exposure ledger: 1019 exact sequences, 0 banana groups
- G5 exposure classification: 1019 exact sequences, 0 banana groups
- acquisition candidate_acquisition.json: 316 exact sequences, 0 banana groups
- acquisition reference_acquisition.json: 1019 exact sequences, 0 banana groups

## Conclusion
No banana reference sequence is eligible for an independent evaluation population: all 100 are classified DEVELOPMENT_EXPLORATORY in the G5 exposure ledger, and group-level overlap removes all but the group-47 sequences, which are still exact-exposed.

Note: group token 47 is the only reference banana group not represented in any other R4 manifest's banana sequences, but its 5 sequences are still exact members of the G5 exposure ledger (DEVELOPMENT_EXPLORATORY), so they are excluded by exact identity.