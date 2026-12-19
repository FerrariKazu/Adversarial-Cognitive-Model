"""Typed data contracts shared by every subsystem (the 'interface contract').

All records are plain dataclasses with ``to_dict``/``from_dict`` round-tripping through canonical
JSON so that they can be hashed, stored in the ledger, and re-loaded bit-exactly.
Numpy arrays are used for numeric payloads; they are stored as float64 lists rounded to
``hashing.FLOAT_DECIMALS`` decimals when serialised, therefore *the ledger-resident (canonical)
version of a record is the single source of truth for integration* (``EvidenceRecord.canonical()``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .errors import ProvenanceError, ReliabilityClaimError
from .hashing import canonical_json, sha256_obj
from .provenance import MaskSource, Provenance, ReliabilityStatus


# ----------------------------------------------------------------------------- label space
@dataclass(frozen=True)
class ClassSpace:
    names: Tuple[str, ...]

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def space_id(self) -> str:
        return sha256_obj(list(self.names))[:16]

    def index(self, name: str) -> int:
        return self.names.index(name)


# ----------------------------------------------------------------------------- camera
def _as_tuple(a, n):
    t = tuple(float(x) for x in np.asarray(a, dtype=np.float64).reshape(-1))
    if len(t) != n:
        raise ValueError(f"expected {n} values, got {len(t)}")
    return t


@dataclass(frozen=True)
class CameraView:
    """World->camera transform ``x_cam = R_wc @ x_world + t_wc`` (column-vector convention)."""

    R_wc: Tuple[float, ...]
    t_wc: Tuple[float, ...]
    focal: Tuple[float, float] = (1.0, 1.0)
    principal: Tuple[float, float] = (0.0, 0.0)
    convention: str = "x_cam=R_wc x_world+t_wc"

    @staticmethod
    def from_matrices(R_wc, t_wc, focal=(1.0, 1.0), principal=(0.0, 0.0)) -> "CameraView":
        return CameraView(_as_tuple(R_wc, 9), _as_tuple(t_wc, 3), _as_tuple(focal, 2), _as_tuple(principal, 2))

    @staticmethod
    def from_pytorch3d(R, T, focal=(1.0, 1.0), principal=(0.0, 0.0)) -> "CameraView":
        """CO3D/PyTorch3D stores row-vector convention ``x_cam = x_world @ R + T``."""
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        return CameraView.from_matrices(R.T, np.asarray(T, dtype=np.float64).reshape(3), focal, principal)

    @property
    def R(self) -> np.ndarray:
        return np.asarray(self.R_wc, dtype=np.float64).reshape(3, 3)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.t_wc, dtype=np.float64)

    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def axis(self) -> np.ndarray:
        """Optical axis (camera +z) in world coordinates."""
        return self.R[2, :].copy()

    def relative_to(self, other: "CameraView") -> Tuple[np.ndarray, np.ndarray]:
        """Transform taking points in ``other`` camera frame into this camera frame."""
        R_rel = self.R @ other.R.T
        t_rel = self.t - R_rel @ other.t
        return R_rel, t_rel

    def to_dict(self) -> Dict[str, Any]:
        return {"R_wc": list(self.R_wc), "t_wc": list(self.t_wc), "focal": list(self.focal),
                "principal": list(self.principal), "convention": self.convention}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CameraView":
        return CameraView(tuple(d["R_wc"]), tuple(d["t_wc"]), tuple(d.get("focal", (1.0, 1.0))),
                          tuple(d.get("principal", (0.0, 0.0))), d.get("convention", "x_cam=R_wc x_world+t_wc"))


def viewpoint_angle(a: CameraView, b: CameraView) -> float:
    """Angle (radians) between optical axes: 0 identical viewing direction, pi opposite."""
    c = float(np.clip(np.dot(a.axis(), b.axis()), -1.0, 1.0))
    return math.acos(c)


def center_distance(a: CameraView, b: CameraView) -> float:
    return float(np.linalg.norm(a.center() - b.center()))


def relative_pose_vector(target: CameraView, source: CameraView) -> np.ndarray:
    """12-d conditioning vector: flattened relative rotation (9) and relative translation (3)."""
    R_rel, t_rel = target.relative_to(source)
    return np.concatenate([R_rel.reshape(-1), t_rel]).astype(np.float32)


# ----------------------------------------------------------------------------- observation
@dataclass(frozen=True)
class ObservationMeta:
    source_id: str                      # dataset or device name
    sequence_id: str
    frame_id: int
    image_sha256: str                   # hash of the exact bytes named by hash_kind
    hash_kind: str = "file_bytes"       # "file_bytes" | "decoded_rgb_uint8"
    timestamp: Optional[float] = None
    camera: Optional[CameraView] = None
    image_size: Optional[Tuple[int, int]] = None  # (H, W)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"source_id": self.source_id, "sequence_id": self.sequence_id, "frame_id": int(self.frame_id),
                "image_sha256": self.image_sha256, "hash_kind": self.hash_kind, "timestamp": self.timestamp,
                "camera": self.camera.to_dict() if self.camera else None,
                "image_size": list(self.image_size) if self.image_size else None, "extra": dict(self.extra)}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ObservationMeta":
        return ObservationMeta(d["source_id"], d["sequence_id"], int(d["frame_id"]), d["image_sha256"],
                               d.get("hash_kind", "file_bytes"), d.get("timestamp"),
                               CameraView.from_dict(d["camera"]) if d.get("camera") else None,
                               tuple(d["image_size"]) if d.get("image_size") else None, dict(d.get("extra", {})))


@dataclass(frozen=True)
class FeatureRef:
    """Pointer to a cached feature row; the feature itself is never stored in the ledger."""

    store: str                # logical store/shard path (relative)
    row: int
    encoder_id: str           # e.g. 'timm/vit_base_patch14_dinov2.lvd142m@<rev>'
    feature_sha256: str       # hash of the stored row bytes (dtype+shape+bytes)
    layout: str = "cls+patchmean+grid4"

    def to_dict(self) -> Dict[str, Any]:
        return {"store": self.store, "row": int(self.row), "encoder_id": self.encoder_id,
                "feature_sha256": self.feature_sha256, "layout": self.layout}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "FeatureRef":
        return FeatureRef(d["store"], int(d["row"]), d["encoder_id"], d["feature_sha256"], d.get("layout", ""))


# ----------------------------------------------------------------------------- scores
@dataclass(frozen=True)
class CalibrationInfo:
    method: str
    params_hash: str
    status: ReliabilityStatus = ReliabilityStatus.UNVALIDATED
    certificate_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "params_hash": self.params_hash, "status": self.status.value,
                "certificate_id": self.certificate_id}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CalibrationInfo":
        return CalibrationInfo(d["method"], d["params_hash"], ReliabilityStatus(d["status"]), d.get("certificate_id"))


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


@dataclass(frozen=True)
class ScoreSet:
    """Raw / normalised / calibrated views of one classifier output. They are kept separate on purpose."""

    logits: np.ndarray
    label_space_id: str
    model_id: str
    calibrated: Optional[np.ndarray] = None
    calibration: Optional[CalibrationInfo] = None

    def __post_init__(self):
        object.__setattr__(self, "logits", np.asarray(self.logits, dtype=np.float64).reshape(-1))
        if self.calibrated is not None:
            c = np.asarray(self.calibrated, dtype=np.float64).reshape(-1)
            if c.shape != self.logits.shape or abs(c.sum() - 1.0) > 1e-6 or (c < -1e-12).any():
                raise ValueError("calibrated must be a probability vector with the same length as logits")
            object.__setattr__(self, "calibrated", c)

    @property
    def n_classes(self) -> int:
        return int(self.logits.shape[0])

    def normalized(self) -> np.ndarray:
        """softmax(logits) at T=1. A *normalised score*, not a calibrated probability."""
        return _softmax(self.logits)

    @property
    def is_calibrated(self) -> bool:
        """True only if a calibrator ran AND its certificate passed its predefined criteria."""
        return (self.calibrated is not None and self.calibration is not None
                and self.calibration.status == ReliabilityStatus.VALIDATED)

    def calibrated_probs(self) -> np.ndarray:
        if not self.is_calibrated:
            raise ReliabilityClaimError("calibrated probabilities requested but no validated calibration certificate exists")
        return self.calibrated  # type: ignore[return-value]

    def to_dict(self) -> Dict[str, Any]:
        return {"logits": self.logits, "label_space_id": self.label_space_id, "model_id": self.model_id,
                "calibrated": self.calibrated, "calibration": self.calibration.to_dict() if self.calibration else None}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ScoreSet":
        def arr(x):
            if x is None:
                return None
            if isinstance(x, dict) and "__nd__" in x:
                return np.asarray(x["v"], dtype=np.float64).reshape(x["__nd__"])
            return np.asarray(x, dtype=np.float64)
        return ScoreSet(arr(d["logits"]), d["label_space_id"], d["model_id"], arr(d.get("calibrated")),
                        CalibrationInfo.from_dict(d["calibration"]) if d.get("calibration") else None)


@dataclass(frozen=True)
class Uncertainty:
    """Predictive-uncertainty descriptors. Descriptors are not probabilities of correctness unless
    ``p_correct`` is set AND ``status == VALIDATED``."""

    entropy: Optional[float] = None
    margin: Optional[float] = None
    max_prob: Optional[float] = None
    epistemic: Optional[float] = None      # e.g. ensemble disagreement / mutual information
    aleatoric: Optional[float] = None
    ood_score: Optional[float] = None      # distribution-shift indicator (higher = more atypical)
    p_correct: Optional[float] = None      # learned error-predictor output
    method: str = "none"
    status: ReliabilityStatus = ReliabilityStatus.NONE
    certificate_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in ("entropy", "margin", "max_prob", "epistemic", "aleatoric",
                                           "ood_score", "p_correct", "method", "certificate_id")}
        d["status"] = self.status.value
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Uncertainty":
        d = dict(d)
        d["status"] = ReliabilityStatus(d.get("status", "NONE"))
        return Uncertainty(**d)

    @staticmethod
    def from_probs(p: np.ndarray, method: str = "softmax-descriptors") -> "Uncertainty":
        p = np.asarray(p, dtype=np.float64)
        ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum())
        s = np.sort(p)[::-1]
        return Uncertainty(entropy=ent, margin=float(s[0] - s[1]) if len(s) > 1 else float(s[0]),
                           max_prob=float(s[0]), method=method, status=ReliabilityStatus.UNVALIDATED)


@dataclass(frozen=True)
class QualityAssessment:
    quality: float = 1.0                 # overall in [0,1]
    sharpness: Optional[float] = None
    exposure: Optional[float] = None
    contrast: Optional[float] = None
    visibility: Optional[float] = None   # visible fraction of the object, in [0,1]
    method: str = "none"
    status: ReliabilityStatus = ReliabilityStatus.NONE

    def __post_init__(self):
        if not (0.0 <= float(self.quality) <= 1.0):
            raise ValueError("quality must be in [0,1]")

    def to_dict(self) -> Dict[str, Any]:
        return {"quality": self.quality, "sharpness": self.sharpness, "exposure": self.exposure,
                "contrast": self.contrast, "visibility": self.visibility, "method": self.method,
                "status": self.status.value}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "QualityAssessment":
        d = dict(d)
        d["status"] = ReliabilityStatus(d.get("status", "NONE"))
        return QualityAssessment(**d)


# ----------------------------------------------------------------------------- evidence record
@dataclass(frozen=True)
class EvidenceRecord:
    meta: ObservationMeta
    scores: ScoreSet
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    quality: QualityAssessment = field(default_factory=QualityAssessment)
    feature_ref: Optional[FeatureRef] = None
    object_id: Optional[str] = None
    provenance: Provenance = Provenance.OBSERVED
    provenance_note: str = ""            # how the evidence was produced (pipeline version, mask source, ...)
    encoder_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"meta": self.meta.to_dict(), "scores": self.scores.to_dict(), "uncertainty": self.uncertainty.to_dict(),
                "quality": self.quality.to_dict(), "feature_ref": self.feature_ref.to_dict() if self.feature_ref else None,
                "object_id": self.object_id, "provenance": self.provenance.value,
                "provenance_note": self.provenance_note, "encoder_id": self.encoder_id}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "EvidenceRecord":
        return EvidenceRecord(ObservationMeta.from_dict(d["meta"]), ScoreSet.from_dict(d["scores"]),
                              Uncertainty.from_dict(d["uncertainty"]), QualityAssessment.from_dict(d["quality"]),
                              FeatureRef.from_dict(d["feature_ref"]) if d.get("feature_ref") else None,
                              d.get("object_id"), Provenance(d["provenance"]), d.get("provenance_note", ""),
                              d.get("encoder_id", ""))

    def canonical(self) -> "EvidenceRecord":
        """Round-trip through canonical JSON: the representation that is ledger-resident."""
        return EvidenceRecord.from_dict(json.loads(canonical_json(self.to_dict()), object_hook=_nd_hook))

    @property
    def dedup_key(self) -> str:
        """Exact-duplicate identity: same image bytes processed by the same encoder+head."""
        return sha256_obj([self.meta.image_sha256, self.meta.hash_kind, self.encoder_id, self.scores.model_id,
                           self.object_id])[:32]

    @property
    def evidence_id(self) -> str:
        return sha256_obj(self.canonical().to_dict())[:32]


def _nd_hook(d: Dict[str, Any]) -> Any:
    if "__nd__" in d and "v" in d:
        return {"__nd__": d["__nd__"], "v": d["v"]}
    return d


# ----------------------------------------------------------------------------- objects (W1)
@dataclass(frozen=True)
class ObjectState:
    """Typed object-state representation consumed by W2/W3/W4."""

    object_id: str
    appearance: np.ndarray                      # (D,) object embedding
    box_xyxy: Optional[Tuple[float, float, float, float]] = None   # normalised image coords
    centroid_xy: Optional[Tuple[float, float]] = None
    camera: Optional[CameraView] = None
    pose_embedding: Optional[np.ndarray] = None
    visibility: float = 1.0
    quality: float = 1.0
    mask_source: MaskSource = MaskSource.NONE
    state_delta: Optional[np.ndarray] = None    # appearance change vs previous observation of this object
    status: str = "ACTIVE"                      # ACTIVE | OCCLUDED | LOST
    last_frame_id: int = -1
    n_observations: int = 1
    provenance: Provenance = Provenance.INFERRED  # derived from OBSERVED data; PREDICTED when produced by W4

    @property
    def occlusion(self) -> float:
        return float(1.0 - self.visibility)

    def require_not_predicted(self) -> None:
        if self.provenance in (Provenance.PREDICTED, Provenance.SIMULATED):
            raise ProvenanceError(f"object state {self.object_id} has provenance {self.provenance.value}")


# ----------------------------------------------------------------------------- latent state (W4)
@dataclass(frozen=True)
class LatentState:
    """Structured state of the world model. ``provenance`` says whether it was estimated from observations
    (INFERRED) or rolled out by a predictor (PREDICTED/SIMULATED)."""

    tokens: np.ndarray                       # (N_obj, D) object latents
    belief: np.ndarray                       # (C,) class belief (probabilities)
    n_eff: float = 0.0
    camera: Optional[CameraView] = None
    time: float = 0.0
    uncertainty: Optional[np.ndarray] = None  # per-token predictive std (same shape as tokens) or None
    history_ids: Tuple[str, ...] = ()
    provenance: Provenance = Provenance.INFERRED
    reliability: ReliabilityStatus = ReliabilityStatus.UNVALIDATED

    def as_evidence_record(self, *_a, **_k):
        raise ProvenanceError(f"a {self.provenance.value} latent state can never be converted into observed evidence")


# ----------------------------------------------------------------------------- sensor observation (WP09)
@dataclass(frozen=True)
class SensorObservation:
    """A scalar-sensor observation: summary features (not class evidence).

    ``quality`` travels with the observation; ``noise``/``noise_sigma`` are derived from the
    sensor certificate.  Conversion to evidence happens only through an existing, reviewed path.
    """

    sensor_id: str
    modality: str
    unit: str
    mean: float
    std: float
    slope: float
    range: float
    out_of_range_fraction: float
    quality: float = 1.0
    noise: float = 0.0
    noise_sigma: Optional[float] = None
    certificate_id: Optional[str] = None
    at: Optional[float] = None

    def __post_init__(self):
        if not (0.0 <= float(self.quality) <= 1.0):
            raise ValueError("quality must be in [0,1]")

    @property
    def rng(self) -> float:
        return self.range

    @property
    def features(self) -> Dict[str, float]:
        return {
            "mean": float(self.mean),
            "std": float(self.std),
            "slope": float(self.slope),
            "range": float(self.range),
            "out_of_range_fraction": float(self.out_of_range_fraction),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "modality": self.modality,
            "unit": self.unit,
            "mean": float(self.mean),
            "std": float(self.std),
            "slope": float(self.slope),
            "range": float(self.range),
            "out_of_range_fraction": float(self.out_of_range_fraction),
            "quality": float(self.quality),
            "noise": float(self.noise),
            "noise_sigma": (None if self.noise_sigma is None else float(self.noise_sigma)),
            "certificate_id": self.certificate_id,
            "at": self.at,
            "features": self.features,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SensorObservation":
        dd = dict(d)
        # features may supply values
        feats = dd.pop("features", None)
        if isinstance(feats, dict):
            dd.setdefault("mean", feats.get("mean", 0.0))
            dd.setdefault("std", feats.get("std", 0.0))
            dd.setdefault("slope", feats.get("slope", 0.0))
            dd.setdefault("range", feats.get("range", 0.0))
            dd.setdefault("out_of_range_fraction", feats.get("out_of_range_fraction", 0.0))
        return SensorObservation(
            sensor_id=dd["sensor_id"],
            modality=dd["modality"],
            unit=dd["unit"],
            mean=float(dd.get("mean", 0.0)),
            std=float(dd.get("std", 0.0)),
            slope=float(dd.get("slope", 0.0)),
            range=float(dd.get("range", 0.0)),
            out_of_range_fraction=float(dd.get("out_of_range_fraction", 0.0)),
            quality=float(dd.get("quality", 1.0)),
            noise=float(dd.get("noise", dd.get("noise_level", 0.0))),
            noise_sigma=(None if dd.get("noise_sigma") is None else float(dd["noise_sigma"])),
            certificate_id=dd.get("certificate_id"),
            at=dd.get("at"),
        )
