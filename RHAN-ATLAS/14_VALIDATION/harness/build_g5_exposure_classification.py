#!/usr/bin/env python3
"""Build the G5 sequence exposure classification and quarantine registry.

Inputs (read-only, hashed, never modified):

* ``14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json`` — the audited 1,019-sequence
  exposure ledger.
* ``../research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json``
  — Stage 1B category and split per sequence.
* ``../research/stage1c_preflight_v1/stage1c_split_manifest.json`` — Stage 1C
  category and partition per planned sequence.
* ``../research/stage1d_m2_expanded_pilot_execution_v1/pilot_sequence_manifest.csv``
  — pilot category per sequence.

Outputs:

* ``14_VALIDATION/G5_QUARANTINE_REGISTRY.json``
* ``14_VALIDATION/G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json``

The script is deterministic: the only timestamp it writes comes from the ledger.
Run from the repository root:

    python3 RHAN-ATLAS/14_VALIDATION/harness/build_g5_exposure_classification.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from rhan_atlas.data.exposure import (  # noqa: E402
    ExposureSource,
    QuarantineEntry,
    QuarantineRegistry,
    SequenceExposure,
    build_classification,
    verify_classification,
)

LEDGER = ROOT / "RHAN-ATLAS/14_VALIDATION/G5_HOLDOUT_EXPOSURE_LEDGER.json"
STAGE1B = ROOT / "research/stage1b_evidence_integration_v1/STAGE1B_ACQUISITION_MANIFEST.json"
STAGE1C = ROOT / "research/stage1c_preflight_v1/stage1c_split_manifest.json"
PILOT = ROOT / "research/stage1d_m2_expanded_pilot_execution_v1/pilot_sequence_manifest.csv"
OUT_CLASSIFICATION = ROOT / "RHAN-ATLAS/14_VALIDATION/G5_SEQUENCE_EXPOSURE_CLASSIFICATION.json"
OUT_REGISTRY = ROOT / "RHAN-ATLAS/14_VALIDATION/G5_QUARANTINE_REGISTRY.json"

PARTITION_PURPOSE = {
    "stage1b": "DINOv2 feature extraction and evidence integration",
    "stage1c": "checkpoint training, model selection, locked test evaluation",
    "stage1d_pilot": "feature extraction and frozen-checkpoint diagnostic inference",
}

PARTITION_FEATURES = {
    "stage1b": "stage1b_dinov2_features",
    "stage1c": "stage1c_candidate_features (partition-level record; per-sequence row counts not enumerated)",
    "stage1d_pilot": "stage1d_pilot_features",
}

PARTITION_LINEAGE = {
    "stage1b": "dinov2_frozen_encoder (public pretrained; not fitted on CO3D)",
    "stage1c": "stage1c_checkpoint",
    "stage1d_pilot": "pilot_inference_with_stage1c_checkpoints",
}

STAGE1C_ROLE_LINEAGE = {
    "train": "stage1c_checkpoint_training",
    "validation": "stage1c_checkpoint_selection",
    "test": "stage1c_locked_test_evaluation",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage1b_roles() -> dict[str, str]:
    records = json.loads(STAGE1B.read_text())["records"]
    roles: dict[str, str] = {}
    for record in records:
        roles[record["sequence_id"]] = record["partition"]
    return roles


def stage1c_roles() -> dict[str, str]:
    manifest = json.loads(STAGE1C.read_text())
    roles: dict[str, str] = {}
    for category, block in manifest["categories"].items():
        for partition, entries in block["sequences"].items():
            for entry in entries:
                roles[entry["sequence_id"]] = partition
    return roles


def pilot_roles() -> dict[str, str]:
    roles: dict[str, str] = {}
    with PILOT.open(newline="") as handle:
        for row in csv.DictReader(handle):
            roles[row["sequence_id"]] = "pilot"
    return roles


def categories_by_sequence() -> dict[str, str]:
    categories: dict[str, str] = {}
    conflicts: dict[str, set[str]] = defaultdict(set)

    for record in json.loads(STAGE1B.read_text())["records"]:
        conflicts[record["sequence_id"]].add(record["category"])
    manifest = json.loads(STAGE1C.read_text())
    for category, block in manifest["categories"].items():
        for entries in block["sequences"].values():
            for entry in entries:
                conflicts[entry["sequence_id"]].add(category)
    with PILOT.open(newline="") as handle:
        for row in csv.DictReader(handle):
            conflicts[row["sequence_id"]].add(row["category"])

    for sequence_id, found in conflicts.items():
        if len(found) != 1:
            raise ValueError(f"{sequence_id} has conflicting categories {sorted(found)}")
        categories[sequence_id] = found.pop()
    return categories


def registry() -> QuarantineRegistry:
    entries = [
        QuarantineEntry(
            sequence_id="12_104_640",
            category="apple",
            reason=(
                "Near-identical capture of Stage 1C training sequence 12_108_643 "
                "(same physical object/session, frames 1 and 55, dHash 0/1, pixel MSE "
                "7.42/11.29). Excluded from Stage 1C before acquisition."
            ),
            related_sequence_ids=("12_108_643",),
            source_records=(
                "research/stage1c_final_readiness_v1/near_duplicate_final.csv",
                "research/stage1c_post_acquisition_closeout_v1/cross_partition_register.csv",
                "research/stage1c_post_acquisition_closeout_v1/cross_partition_adjudication.md",
            ),
            frame_evidence=(
                "Stage 1C: 0 rows in the frozen final manifest and 0 rows in the "
                "acquisition manifest. Stage 1B: 8 frames in the validation partition. "
                "Stage 1D pilot: 8 frames and 24 prediction rows (8 models x 3 seeds) "
                "inside the pilot's 12,000-row output."
            ),
            disposition="excluded from Stage 1C; retained in Stage 1B and pilot history unchanged",
            propagated_to=("stage1c",),
            gaps=(
                "not propagated to Stage 1B, where the sequence is a validation member "
                "while its near-duplicate is a training member",
                "not propagated to the Stage 1D pilot, which reused the sequence under "
                "diagnostic inference",
                "no versioned written exception exists",
            ),
        ),
        QuarantineEntry(
            sequence_id="120_14058_28338",
            category="orange",
            reason=(
                "Overlapping captures of the same object/session as Stage 1C training "
                "sequence 120_14053_27893 (same archive orange_002.zip; interleaved "
                "8x8 frame matrix, dHash 0-7, correlation up to 0.9988)."
            ),
            related_sequence_ids=("120_14053_27893",),
            source_records=(
                "research/stage1c_post_acquisition_closeout_v1/validation_exclusion_amendment.csv",
                "research/stage1c_post_acquisition_closeout_v1/cross_partition_register.csv",
                "research/stage1c_post_acquisition_closeout_v1/evidence/orange_pairwise_matrix.csv",
            ),
            frame_evidence="8 validation frames excluded by amendment VEA-2026-001",
            disposition="excluded from Stage 1C validation by VEA-2026-001 v1",
            propagated_to=("stage1c",),
            gaps=(
                "Stage 1B used 120_14053_27893 and 120_14058_28338 in the same or "
                "different partitions must be checked before any reuse; not yet recorded",
            ),
        ),
    ]
    return QuarantineRegistry(entries)


def main() -> int:
    ledger_bytes = LEDGER.read_bytes()
    ledger = json.loads(ledger_bytes)
    category_of = categories_by_sequence()
    roles = {
        "stage1b": stage1b_roles(),
        "stage1c": stage1c_roles(),
        "stage1d_pilot": pilot_roles(),
    }
    quarantine = registry()

    exposures: list[SequenceExposure] = []
    for partition in ledger["partitions"]:
        name = partition["name"]
        for sequence_id in partition["sequence_ids"]:
            if sequence_id not in category_of:
                raise ValueError(f"{sequence_id} has no category in any source manifest")
            role = roles[name].get(sequence_id)
            sources = [
                ExposureSource(
                    partition=name,
                    purpose=PARTITION_PURPOSE[name],
                    role=role,
                )
            ]
            lineage = [PARTITION_LINEAGE[name]]
            if name == "stage1c" and role in STAGE1C_ROLE_LINEAGE:
                lineage.append(STAGE1C_ROLE_LINEAGE[role])
            exposures.append(
                SequenceExposure(
                    sequence_id=sequence_id,
                    category=category_of[sequence_id],
                    sources=tuple(sources),
                    annotation_exposure="none_recorded",
                    derived_feature_exposure=(PARTITION_FEATURES[name],),
                    model_lineage=tuple(lineage),
                )
            )

    # A sequence can appear in more than one ledger partition; merge its records.
    merged: dict[str, SequenceExposure] = {}
    for exposure in exposures:
        if exposure.sequence_id not in merged:
            merged[exposure.sequence_id] = exposure
            continue
        current = merged[exposure.sequence_id]
        merged[exposure.sequence_id] = SequenceExposure(
            sequence_id=current.sequence_id,
            category=current.category,
            sources=current.sources + exposure.sources,
            annotation_exposure=current.annotation_exposure,
            derived_feature_exposure=tuple(
                dict.fromkeys(current.derived_feature_exposure + exposure.derived_feature_exposure)
            ),
            model_lineage=tuple(
                dict.fromkeys(current.model_lineage + exposure.model_lineage)
            ),
        )

    if len(merged) != ledger["union_sequence_count"]:
        raise SystemExit(
            f"classified {len(merged)} sequences, ledger reports {ledger['union_sequence_count']}"
        )

    artifact = build_classification(
        list(merged.values()),
        registry=quarantine,
        source_ledger_sha256=hashlib.sha256(ledger_bytes).hexdigest(),
        generated_at_utc=ledger["generated_at_utc"],
    )
    artifact["partition_notes"] = {
        "stage1b": "100 sequences / 767 frames; images only, no mask or box acquisition",
        "stage1c": "499 sequences / 3,866 acquired members; checkpoint training and selection",
        "stage1d_pilot": "500 sequences / 4,000 frames; 12,000 diagnostic prediction rows",
        "annotation_exposure": (
            "No CO3D mask or box archive was acquired for any partition; CO3D sequence "
            "metadata read during planning is not box/annotation exposure"
        ),
        "merge_rule": (
            "A sequence present in several partitions is recorded once with all sources; "
            "its classification remains DEVELOPMENT_EXPLORATORY"
        ),
    }
    # Recompute the root over the final body including the notes.
    from rhan_atlas.data.exposure import sha256_json

    body = {k: v for k, v in artifact.items() if k not in {"root_sha256", "generated_at_utc"}}
    artifact["root_sha256"] = sha256_json(body)
    verify_classification(artifact)

    OUT_REGISTRY.write_text(json.dumps(quarantine.to_dict(), indent=2, sort_keys=True) + "\n")
    OUT_CLASSIFICATION.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")

    counts = artifact["counts"]
    print(f"sequences: {counts['total_sequences']}")
    print(f"development/exploratory: {counts['DEVELOPMENT_EXPLORATORY']}")
    print(f"confirmatory-eligible: {counts['CONFIRMATORY_ELIGIBLE']}")
    print(f"quarantined: {counts['quarantined_sequences']}")
    print(f"root: {artifact['root_sha256']}")
    print(f"registry root: {quarantine.to_dict()['root_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
