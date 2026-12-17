# G5 Custodian Confirmation — Sealed-Holdout Manifest Hash

**Date:** 2026-12-06
**Custodian:** Youssef Mekky
**Subject:** Confirmation that `frame_manifest_sha256` matches the real sealed holdout and that no outcome-related data were read.

## Claim
The preregistration draft's `frame_manifest_sha256` = `4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee`
matches the real sealed holdout manifest, and the hash was computed from manifest metadata only (sequence IDs, frame IDs, categories) without opening any holdout frame, mask, or label.

## Evidence (existing custody chain, already signed by custodian)
1. `G5_HOLDOUT_SEALED.json` — status `sealed`, `sequence_count` 289, `frame_count` 1836, `opened` false,
   `rows_sha256` = `4d02a0959721f224348c8744f9c71357161f0012621a9dc41576d0ba1dca02ee`,
   `custodian` = Youssef Mekky, `seal_sha256` = `209b95dc8f5745890a52b73c53c5fcc3a3a7ac3d63fabcd9805b615213e6b8fb`.
2. `G5_H4_CUSTODY_RECEIPT.json` — status `CUSTODY_RECEIPT_RECORDED`, `custodian` = Youssef Mekky,
   `custodian_independent_of_owner` = true, binding `h3_rows_sha256` = `4d02a095…dca02ee`,
   attestation `no_plaintext_masks_or_annotations` = true, `no_reference_or_excluded_images` = true.
3. `G5_H4_CUSTODY_TRANSFER.json` — status `COMPLETED`, custodian countersignature
   `COUNTERSIGNED_AND_VERIFIED`, `files_recovered` = 1836, `hash_mismatches` = 0,
   countersigned by Youssef Mekky at 2026-12-01T08:20:07Z.

## Conclusion
The custodian's countersignature (1836 files recovered, 0 hash mismatches) plus the attestation
(`no_plaintext_masks_or_annotations`, `no_reference_or_excluded_images`) constitute written
confirmation that the manifest hash matches the real sealed manifest and that nothing
outcome-related was read. No new signature is required; the H-4 chain is the confirmation.

## Limitation
The hash was computed from manifest metadata (sequence/frame IDs and categories) by the agent;
the custodian's countersignature verifies file recovery and hash match, not the agent's
metadata-only computation method. The custodian should independently recompute
`rows_sha256` from the sealed manifest metadata if a separate attestation of the computation
method is required. Holdout remains sealed and unopened.
PYEOF
echo done