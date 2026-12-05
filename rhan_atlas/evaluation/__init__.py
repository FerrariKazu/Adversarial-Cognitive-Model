"""G5-v2 evaluation infrastructure.

This package contains detection evaluation (AP50, IoU matching), detection-factor
calibration metrics, sequence-level aggregation, paired bootstrap uncertainty,
preregistration records, and reproducible result serialization.

Everything here is developed and tested on synthetic fixtures. Synthetic results
are NEVER reported as G5 evidence. G5 remains NOT RUN.
"""

from rhan_atlas.evaluation.bootstrap import (
    CATEGORY_BALANCED_ESTIMAND,
    CategoryBalancedBootstrapResult,
    category_balanced_paired_bootstrap,
    paired_sequence_bootstrap,
)
from rhan_atlas.evaluation.acceptance import ap50_rule_a_decision
from rhan_atlas.evaluation.aggregation import (
    AGGREGATIONS,
    CategoryBalancedPairedReport,
    CategoryBalancedReport,
    aggregation_table,
    category_balanced_sequence_ap50,
    category_balanced_sequence_ap50_paired_report,
    category_balanced_sequence_ap50_report,
    frame_macro_ap50,
    pooled_ap50,
    sequence_mean_ap50,
)
from rhan_atlas.evaluation.detection import (
    Box,
    DetectionCandidate,
    EmptyEvaluationPopulationError,
    EmptyGroundTruthError,
    FrameIdentityError,
    GroundTruth,
    MatchResult,
    OutputContractError,
    ap50,
    estimate_prior,
    ground_truth_free_sequences,
    match_detections,
    sequence_ap50,
)
from rhan_atlas.evaluation.g5_contract import (
    FRAME_MANIFEST_SCHEMA,
    FrameManifest,
    FrameRecord,
    PopulationReport,
    check_evaluation_contract,
    evaluate_confirmatory_ap50,
    evaluate_confirmatory_ap50_provenanced,
    evaluate_confirmatory_calibration,
    evaluate_confirmatory_paired_ap50,
)
from rhan_atlas.evaluation.detection_calibration import (
    binary_brier,
    binary_ece,
    binary_ece_bins,
    binary_nll,
    detection_calibration_labels,
    evaluate_detection_calibration,
    fit_objectness_calibration,
)
from rhan_atlas.evaluation.preregistration import (
    ANALYSIS_PLAN_KEYS,
    CONVENTION_CHOICES,
    G5V2PreregistrationRecord,
    PreregistrationRecord,
)
from rhan_atlas.evaluation.result_serialization import (
    G5EvaluationResult,
    serialize_result,
)

__all__ = [
    "AGGREGATIONS",
    "Box",
    "CATEGORY_BALANCED_ESTIMAND",
    "CategoryBalancedBootstrapResult",
    "CategoryBalancedPairedReport",
    "CategoryBalancedReport",
    "DetectionCandidate",
    "EmptyEvaluationPopulationError",
    "EmptyGroundTruthError",
    "FRAME_MANIFEST_SCHEMA",
    "FrameIdentityError",
    "FrameManifest",
    "FrameRecord",
    "GroundTruth",
    "MatchResult",
    "OutputContractError",
    "PopulationReport",
    "G5EvaluationResult",
    "aggregation_table",
    "ap50_rule_a_decision",
    "category_balanced_paired_bootstrap",
    "category_balanced_sequence_ap50",
    "category_balanced_sequence_ap50_paired_report",
    "category_balanced_sequence_ap50_report",
    "check_evaluation_contract",
    "evaluate_confirmatory_ap50",
    "evaluate_confirmatory_ap50_provenanced",
    "evaluate_confirmatory_calibration",
    "evaluate_confirmatory_paired_ap50",
    "frame_macro_ap50",
    "ground_truth_free_sequences",
    "pooled_ap50",
    "sequence_mean_ap50",
    "ANALYSIS_PLAN_KEYS",
    "CONVENTION_CHOICES",
    "G5V2PreregistrationRecord",
    "PreregistrationRecord",
    "ap50",
    "binary_brier",
    "binary_ece",
    "binary_ece_bins",
    "detection_calibration_labels",
    "binary_nll",
    "estimate_prior",
    "evaluate_detection_calibration",
    "fit_objectness_calibration",
    "match_detections",
    "paired_sequence_bootstrap",
    "serialize_result",
    "sequence_ap50",
]