"""Wave 3 visual perception: measurements, ontology, calibration, factors.

Importing the package root intentionally does not import this module; downstream
users import ``rhan_atlas.perception`` explicitly so the torch dependency remains
outside the standard-library oracle path.
"""

from rhan_atlas.perception.calibration import (
    CALIBRATION_ARTIFACT_VERSION,
    CALIBRATION_VERSION,
    CalibrationArtifact,
    CalibrationError,
    CalibrationMetrics,
    CalibrationRegistry,
    continuous_calibration_status,
    default_calibration_artifacts,
    evaluate_calibration,
)
from rhan_atlas.perception.encoder import (
    DINOV2_VITB14_SHA256,
    DINOV2_VITB14_URL,
    DINOV2_VITB14_VERSION,
    ENCODER_VERSION,
    PREPROCESS_VERSION,
    BackboneOutput,
    DeformableAttention2D,
    DINOv2Backbone,
    FPN,
    PreprocessConfig,
    QueryDecoder,
    VisualEncoder,
    load_dinov2_vitb14,
    preprocess_batch,
    preprocess_image,
    verify_dinov2_checkpoint,
)
from rhan_atlas.perception.factor_compiler import (
    FACTOR_COMPILER_VERSION,
    CompilationResult,
    FactorCompiler,
    factor_with_neutral_certificate,
)
from rhan_atlas.perception.heads import TYPED_HEADS_VERSION, HeadOutputs, TypedHeads
from rhan_atlas.perception.ontology import (
    ONTOLOGY_VERSION,
    PROPOSITIONS,
    UnsupportedProposition,
    get_proposition,
    require_compilable,
    state_vocabulary,
    validate_ontology_version,
)
from rhan_atlas.perception.types import DetectionMeasurements, GeometryMeasurement, VisualMeasurements

__all__ = [
    "CALIBRATION_ARTIFACT_VERSION",
    "CALIBRATION_VERSION",
    "CalibrationArtifact",
    "CalibrationError",
    "CalibrationMetrics",
    "CalibrationRegistry",
    "DINOV2_VITB14_SHA256",
    "DINOV2_VITB14_URL",
    "DINOV2_VITB14_VERSION",
    "ENCODER_VERSION",
    "PREPROCESS_VERSION",
    "BackboneOutput",
    "DeformableAttention2D",
    "DINOv2Backbone",
    "DetectionMeasurements",
    "FPN",
    "FACTOR_COMPILER_VERSION",
    "CompilationResult",
    "FactorCompiler",
    "GeometryMeasurement",
    "HeadOutputs",
    "ONTOLOGY_VERSION",
    "PROPOSITIONS",
    "PreprocessConfig",
    "QueryDecoder",
    "TYPED_HEADS_VERSION",
    "TypedHeads",
    "UnsupportedProposition",
    "VisualEncoder",
    "VisualMeasurements",
    "continuous_calibration_status",
    "default_calibration_artifacts",
    "evaluate_calibration",
    "factor_with_neutral_certificate",
    "get_proposition",
    "load_dinov2_vitb14",
    "preprocess_batch",
    "preprocess_image",
    "require_compilable",
    "state_vocabulary",
    "validate_ontology_version",
    "verify_dinov2_checkpoint",
]
