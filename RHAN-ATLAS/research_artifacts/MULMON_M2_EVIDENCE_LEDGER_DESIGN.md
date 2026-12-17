# MULMON_M2_EVIDENCE_LEDGER_DESIGN

## Overview

External, append-only ledger (`MulMON_REPRODUCTION/evidence_ledger.py`). Does not modify MulMON inputs, inference order, latent updates, or sampling. Records observations and state references.

## Record fields

- Evidence ID
- Source scene ID
- Source view ID
- Input hash (exact normalized input)
- Viewpoint metadata
- Timestamp / frame index
- Model checkpoint hash
- Preprocessing version
- Observation order
- State-before reference (hash of serialized `lmbda`)
- State-after reference
- Random generator state reference (hash)
- Update result metadata (processed flag, nelbo, skip reason)
- Status: received / processed / duplicated / skipped / rejected

## State storage

State snapshots (`lmbda` [K,2D]) stored in an in-memory and serialized state store keyed by tensor hash. Ledger references by hash; `EvidenceLedger.load` restores the state store. Hashes verified on load (max abs diff 0.0).

## Duplicate handling

- `DuplicateDetector` (`MulMON_REPRODUCTION/duplicate_detector.py`) uses exact normalized input hashes only.
- First occurrence: register hash -> evidence ID; status processed.
- Duplicate receipt: new ledger record, `original_evidence_id` and `duplicate_of` set, status `duplicated` (if processed) or `skipped` (if suppressed). Provenance never deleted.

## Replay

Under fixed RNG seed, state snapshots + RNG state reference allow replay. Query predictions remain stochastic unless RNG state is restored; ledger stores RNG state hash (and full state in state store). Verified: max state diff 0.0, max query recon diff 0.0 across 10 scenes × 2 episodes.

## Limitations

- Ledger cannot attribute individual latent dimensions/slots to specific observations (coupled refinement).
- State snapshot does not imply causal influence.
- No semantic redundancy, complementarity, or contradiction detection.
