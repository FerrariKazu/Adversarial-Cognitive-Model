"""Data-side tooling for G5: annotation matching, box derivation, manifests.

None of this acquires data. The acquisition entry point refuses to run unless an
explicit ``annotation_acquisition`` authorization record exists, because a
manifest is not permission.
"""

from rhan_atlas.data.annotation_pipeline import (
    AnnotationRecord,
    AuthorizationBlocked,
    BoxDerivationRule,
    ManifestIntegrityError,
    SupervisionUnavailable,
    audit_duplicate_content,
    audit_sequence_disjoint_splits,
    build_annotation_manifest,
    derive_box,
    match_annotations_to_frames,
    require_acquisition_authorization,
    verify_annotation_manifest,
    verify_mask_hash,
)

__all__ = [
    "AnnotationRecord",
    "AuthorizationBlocked",
    "BoxDerivationRule",
    "ManifestIntegrityError",
    "SupervisionUnavailable",
    "audit_duplicate_content",
    "audit_sequence_disjoint_splits",
    "build_annotation_manifest",
    "derive_box",
    "match_annotations_to_frames",
    "require_acquisition_authorization",
    "verify_annotation_manifest",
    "verify_mask_hash",
]
