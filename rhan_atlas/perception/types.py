"""Typed visual measurement contracts for Wave 3.

These objects are measurements, not beliefs.  In particular, objectness is a
detection score; it is not an existence probability, and this module exposes no
posterior or duplicate-canonicalization operation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _require_tensor(value: object, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def _require_scalar(value: torch.Tensor, name: str) -> None:
    if value.numel() != 1:
        raise ValueError(f"{name} must be a scalar tensor")


@dataclass(frozen=True)
class DetectionMeasurements:
    """One local object measurement produced by an object query.

    The fields are deliberately named ``objectness_*`` rather than
    ``existence_*``.  A consumer must not convert objectness into existence
    without the separately specified detection, visibility, and existence model.
    """

    batch_index: int
    query_index: int
    objectness_logit: torch.Tensor
    objectness_probability: torch.Tensor
    box_mean: torch.Tensor
    box_log_variance: torch.Tensor
    mask_logits: torch.Tensor
    category_logits: torch.Tensor
    color_logits: torch.Tensor
    visibility_logits: torch.Tensor
    geometry_log_variance: torch.Tensor
    object_token: torch.Tensor

    def __post_init__(self) -> None:
        if self.batch_index < 0 or self.query_index < 0:
            raise ValueError("batch_index and query_index must be non-negative")
        for name in (
            "objectness_logit",
            "objectness_probability",
            "box_mean",
            "box_log_variance",
            "mask_logits",
            "category_logits",
            "color_logits",
            "visibility_logits",
            "geometry_log_variance",
            "object_token",
        ):
            _require_tensor(getattr(self, name), name)
        _require_scalar(self.objectness_logit, "objectness_logit")
        _require_scalar(self.objectness_probability, "objectness_probability")
        probability = float(self.objectness_probability.detach().cpu())
        if probability < 0.0 or probability > 1.0:
            raise ValueError("objectness_probability must be in [0, 1]")
        if self.box_mean.shape != (4,):
            raise ValueError("box_mean must have shape (4,)")
        if self.box_log_variance.shape != (4,):
            raise ValueError("box_log_variance must have shape (4,)")
        if bool((self.box_mean[2:] <= 0).any()):
            raise ValueError("box width and height must be positive")
        if self.mask_logits.ndim != 2:
            raise ValueError("mask_logits must have shape (H/4, W/4)")
        if self.category_logits.ndim != 1 or self.category_logits.numel() < 2:
            raise ValueError("category_logits must be a vector with at least two states")
        if self.color_logits.ndim != 1 or self.color_logits.numel() < 2:
            raise ValueError("color_logits must be a vector with at least two states")
        if self.visibility_logits.shape != (4,):
            raise ValueError("visibility_logits must have four states")
        if self.geometry_log_variance.shape != (4,):
            raise ValueError("geometry_log_variance must have shape (4,)")
        if self.object_token.ndim != 1:
            raise ValueError("object_token must be one-dimensional")

    @property
    def detection_confidence(self) -> torch.Tensor:
        """The detection score, explicitly not an existence posterior."""

        return self.objectness_probability

    @property
    def has_existence_probability(self) -> bool:
        return False


@dataclass(frozen=True)
class VisualMeasurements:
    """Batch output of the visual encoder.

    ``detections`` contains ``batch_size * num_queries`` local measurements.
    ``scene_token`` has shape ``(batch_size, 256)`` and is context only.
    """

    detections: tuple[DetectionMeasurements, ...]
    scene_token: torch.Tensor
    preprocess_version: str
    encoder_version: str
    checkpoint_id: str
    ontology_version: str
    image_size: tuple[int, int]
    grid_size: tuple[int, int]
    batch_size: int

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        _require_tensor(self.scene_token, "scene_token")
        if self.scene_token.shape != (self.batch_size, 256):
            raise ValueError("scene_token must have shape (batch_size, 256)")
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("image_size must be positive (H, W)")
        if len(self.grid_size) != 2 or min(self.grid_size) < 1:
            raise ValueError("grid_size must be positive (H/14, W/14)")
        if not self.preprocess_version or not self.encoder_version:
            raise ValueError("preprocess_version and encoder_version are required")
        if not self.checkpoint_id or not self.ontology_version:
            raise ValueError("checkpoint_id and ontology_version are required")
        for detection in self.detections:
            if detection.batch_index >= self.batch_size:
                raise ValueError("detection batch_index is outside the batch")

    @property
    def produces_posterior(self) -> bool:
        return False

    @property
    def canonicalizes_duplicates(self) -> bool:
        return False

    @property
    def scene_tokens(self) -> tuple[torch.Tensor, ...]:
        return tuple(self.scene_token[index] for index in range(self.batch_size))


@dataclass(frozen=True)
class GeometryMeasurement:
    """Continuous image-plane geometry measurement for the UKF boundary.

    This is intentionally not an ``EvidenceFactor``.  Continuous geometry is a
    measurement distribution, and the wave does not implement a posterior update.
    """

    mean: Tensor4
    log_variance: Tensor4
    observation_id: str
    encoder_version: str
    preprocess_version: str
    ontology_version: str

    def __post_init__(self) -> None:
        _require_tensor(self.mean, "mean")
        _require_tensor(self.log_variance, "log_variance")
        if self.mean.shape != (4,) or self.log_variance.shape != (4,):
            raise ValueError("geometry mean and log_variance must have shape (4,)")
        if not self.observation_id:
            raise ValueError("observation_id is required")


# A readable alias for the four-vector annotation above without importing typing
# machinery into the public contract name.
Tensor4 = torch.Tensor
