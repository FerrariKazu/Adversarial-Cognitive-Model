"""Per-head calibration artifacts for Wave 3.

Calibration is fitted on validation data only.  An artifact is evidence about
scale, not evidence that the underlying likelihood mechanism is correct.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.perception.ontology import (
    DEFAULT_CATEGORY_VOCABULARY,
    DEFAULT_COLOR_VOCABULARY,
    ONTOLOGY_VERSION,
    VISIBILITY_VOCABULARY,
)

CALIBRATION_ARTIFACT_VERSION = "calibration-artifact-v1"
CALIBRATION_VERSION = "calibration-v1"
ECE_BINS = 15
CALIBRATION_STATUSES = frozenset({"CALIBRATED", "UNCALIBRATED"})


class CalibrationError(ValueError):
    """Fail-closed calibration error."""


@dataclass(frozen=True)
class CalibrationMetrics:
    nll: float
    brier: float
    ece: float
    worst_class_ece: float | None
    class_ece: tuple[float | None, ...]
    reliability: tuple[tuple[float, float, int, float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nll": self.nll,
            "brier": self.brier,
            "ece": self.ece,
            "worst_class_ece": self.worst_class_ece,
            "class_ece": list(self.class_ece),
            "reliability": [
                {
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": count,
                    "confidence": confidence,
                    "accuracy": accuracy,
                }
                for lower, upper, count, confidence, accuracy in self.reliability
            ],
        }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _nll(probabilities: np.ndarray, targets: np.ndarray) -> float:
    chosen = probabilities[np.arange(len(targets)), targets]
    return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))


def _brier(probabilities: np.ndarray, targets: np.ndarray) -> float:
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(targets)), targets] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _ece_binary(scores: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    if len(scores) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(scores))
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (scores >= lower) & (scores <= upper)
        else:
            mask = (scores >= lower) & (scores < upper)
        count = int(mask.sum())
        if count:
            ece += (count / total) * abs(float(correct[mask].mean()) - float(scores[mask].mean()))
    return float(ece)


def evaluate_calibration(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    targets: Sequence[int] | np.ndarray,
    *,
    bins: int = ECE_BINS,
) -> CalibrationMetrics:
    probs = np.asarray(probabilities, dtype=float)
    labels = np.asarray(targets, dtype=int)
    if probs.ndim != 2 or probs.shape[0] != labels.shape[0] or probs.shape[0] == 0:
        raise CalibrationError("probabilities and targets must have aligned non-empty shapes")
    if labels.min() < 0 or labels.max() >= probs.shape[1]:
        raise CalibrationError("target class is outside the probability vector")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise CalibrationError("probabilities must be finite and non-negative")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise CalibrationError("each probability row must sum to one")
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    ece = _ece_binary(confidence, correct, bins)
    class_ece: list[float | None] = []
    for class_index in range(probs.shape[1]):
        mask = labels == class_index
        if not np.any(mask):
            class_ece.append(None)
        else:
            class_ece.append(
                _ece_binary(probs[mask, class_index], labels[mask] == class_index, bins)
            )
    finite_class = [value for value in class_ece if value is not None and math.isfinite(value)]
    edges = np.linspace(0.0, 1.0, bins + 1)
    reliability: list[tuple[float, float, int, float, float]] = []
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        reliability.append(
            (
                lower,
                upper,
                count,
                float(confidence[mask].mean()) if count else 0.0,
                float(correct[mask].mean()) if count else 0.0,
            )
        )
    return CalibrationMetrics(
        nll=_nll(probs, labels),
        brier=_brier(probs, labels),
        ece=float(ece),
        worst_class_ece=max(finite_class) if finite_class else None,
        class_ece=tuple(class_ece),
        reliability=tuple(reliability),
    )


def _fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    best_log_t, best_nll = 0.0, float("inf")
    for log_t in np.linspace(-4.0, 4.0, 161):
        probabilities = _softmax(logits / math.exp(float(log_t)))
        value = _nll(probabilities, targets)
        if value < best_nll:
            best_log_t, best_nll = float(log_t), value
    return best_log_t


def _fit_vector(logits: np.ndarray, targets: np.ndarray, steps: int = 300, lr: float = 0.05) -> np.ndarray:
    classes = logits.shape[1]
    params = np.zeros(2 * classes, dtype=float)
    labels = np.zeros_like(logits)
    labels[np.arange(len(targets)), targets] = 1.0
    for _ in range(steps):
        log_scales = params[:classes]
        biases = params[classes:]
        adjusted = logits * np.exp(log_scales) + biases
        probs = _softmax(adjusted)
        residual = (probs - labels) / len(targets)
        grad_scales = np.sum(residual * logits * np.exp(log_scales), axis=0)
        grad_biases = np.sum(residual, axis=0)
        params[:classes] -= lr * grad_scales
        params[classes:] -= lr * grad_biases
    return params


@dataclass(frozen=True)
class CalibrationArtifact:
    artifact_version: str
    head: str
    method: str
    parameters: tuple[float, ...]
    fit_split: str
    dataset_manifest_sha256: str | None
    checkpoint_sha256: str | None
    ontology_version: str
    class_vocabulary: tuple[str, ...]
    status: str
    reason: str | None
    metrics: Mapping[str, Any] | None
    prior: tuple[float, ...] | None
    provenance: str
    created_at: str
    version: str = CALIBRATION_VERSION

    def __post_init__(self) -> None:
        if self.status not in CALIBRATION_STATUSES:
            raise CalibrationError(f"unknown calibration status {self.status!r}")
        if len(self.class_vocabulary) < 2:
            raise CalibrationError("calibration vocabulary needs at least two states")
        if self.status == "CALIBRATED":
            if self.fit_split != "validation":
                raise CalibrationError("calibration may be fitted on validation data only")
            if not self.parameters or self.metrics is None:
                raise CalibrationError("a calibrated artifact requires parameters and metrics")
            if self.method not in {"temperature", "vector"}:
                raise CalibrationError(f"unsupported calibration method {self.method!r}")
            if not self.dataset_manifest_sha256 or not self.checkpoint_sha256:
                raise CalibrationError(
                    "a calibrated artifact must identify the dataset manifest and checkpoint hashes"
                )

    @property
    def is_calibrated(self) -> bool:
        return self.status == "CALIBRATED"

    @property
    def calibration_version(self) -> str:
        return f"{self.version}:{self.head}:{self.method}:{self.canonical_sha256()[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_version": self.artifact_version,
            "head": self.head,
            "method": self.method,
            "parameters": list(self.parameters),
            "fit_split": self.fit_split,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "ontology_version": self.ontology_version,
            "class_vocabulary": list(self.class_vocabulary),
            "status": self.status,
            "reason": self.reason,
            "metrics": dict(self.metrics) if self.metrics is not None else None,
            "prior": list(self.prior) if self.prior is not None else None,
            "provenance": self.provenance,
            "created_at": self.created_at,
            "version": self.version,
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    def canonical_sha256(self) -> str:
        import hashlib

        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationArtifact":
        return cls(
            artifact_version=str(data["artifact_version"]),
            head=str(data["head"]),
            method=str(data["method"]),
            parameters=tuple(float(value) for value in data.get("parameters", ())),
            fit_split=str(data["fit_split"]),
            dataset_manifest_sha256=data.get("dataset_manifest_sha256"),
            checkpoint_sha256=data.get("checkpoint_sha256"),
            ontology_version=str(data["ontology_version"]),
            class_vocabulary=tuple(str(value) for value in data["class_vocabulary"]),
            status=str(data["status"]),
            reason=data.get("reason"),
            metrics=data.get("metrics"),
            prior=tuple(float(value) for value in data["prior"]) if data.get("prior") is not None else None,
            provenance=str(data["provenance"]),
            created_at=str(data["created_at"]),
            version=str(data.get("version", CALIBRATION_VERSION)),
        )

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.canonical_bytes() + b"\n")
        return self.canonical_sha256()

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationArtifact":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def apply(self, logits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if not self.is_calibrated:
            raise CalibrationError("an uncalibrated artifact cannot produce calibrated probabilities")
        values = np.asarray(logits, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.class_vocabulary):
            raise CalibrationError("logits do not match the calibration vocabulary")
        if self.method == "temperature":
            if len(self.parameters) != 1:
                raise CalibrationError("temperature artifact needs one parameter")
            return _softmax(values / math.exp(self.parameters[0]))
        classes = len(self.class_vocabulary)
        if len(self.parameters) != 2 * classes:
            raise CalibrationError("vector artifact needs scale and bias per class")
        scales = np.exp(np.asarray(self.parameters[:classes]))
        biases = np.asarray(self.parameters[classes:])
        return _softmax(values * scales + biases)

    @classmethod
    def fit(
        cls,
        *,
        head: str,
        logits: Sequence[Sequence[float]] | np.ndarray,
        targets: Sequence[int] | np.ndarray,
        class_vocabulary: Sequence[str],
        fit_split: str,
        dataset_manifest_sha256: str,
        checkpoint_sha256: str,
        ontology_version: str = ONTOLOGY_VERSION,
        method: str = "temperature",
        prior: Sequence[float] | None = None,
        provenance: str = "validation fit",
        created_at: str | None = None,
    ) -> "CalibrationArtifact":
        if fit_split != "validation":
            raise CalibrationError("calibration must be fitted on validation data only")
        values = np.asarray(logits, dtype=float)
        labels = np.asarray(targets, dtype=int)
        if values.ndim != 2 or len(values) != len(labels) or len(labels) == 0:
            raise CalibrationError("logits and targets must have aligned non-empty shapes")
        if values.shape[1] != len(class_vocabulary):
            raise CalibrationError("logit width does not match class vocabulary")
        if labels.min() < 0 or labels.max() >= len(class_vocabulary):
            raise CalibrationError("target class is outside the vocabulary")
        if method == "temperature":
            parameters = (_fit_temperature(values, labels),)
        elif method == "vector":
            parameters = tuple(float(value) for value in _fit_vector(values, labels))
        else:
            raise CalibrationError(f"unsupported calibration method {method!r}")
        # Construct with a temporary non-null metrics mapping because the artifact
        # invariant requires calibrated artifacts to carry metrics.  The final
        # object is created only after those metrics are computed from the fitted
        # parameters.
        artifact = cls(
            artifact_version=CALIBRATION_ARTIFACT_VERSION,
            head=head,
            method=method,
            parameters=parameters,
            fit_split=fit_split,
            dataset_manifest_sha256=dataset_manifest_sha256,
            checkpoint_sha256=checkpoint_sha256,
            ontology_version=ontology_version,
            class_vocabulary=tuple(class_vocabulary),
            status="CALIBRATED",
            reason=None,
            metrics={"status": "PENDING"},
            prior=tuple(float(value) for value in prior) if prior is not None else None,
            provenance=provenance,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
        )
        probabilities = artifact.apply(values)
        metrics = evaluate_calibration(probabilities, labels)
        return replace(artifact, metrics=metrics.to_dict())

    @classmethod
    def uncalibrated(
        cls,
        *,
        head: str,
        class_vocabulary: Sequence[str],
        reason: str,
        ontology_version: str = ONTOLOGY_VERSION,
    ) -> "CalibrationArtifact":
        return cls(
            artifact_version=CALIBRATION_ARTIFACT_VERSION,
            head=head,
            method="none",
            parameters=(),
            fit_split="none",
            dataset_manifest_sha256=None,
            checkpoint_sha256=None,
            ontology_version=ontology_version,
            class_vocabulary=tuple(class_vocabulary),
            status="UNCALIBRATED",
            reason=reason,
            metrics=None,
            prior=None,
            provenance="no validation calibration artifact fitted",
            created_at=datetime.now(timezone.utc).isoformat(),
        )


def default_calibration_artifacts() -> dict[str, CalibrationArtifact]:
    """Return explicit uncalibrated placeholders for each supported head.

    These are status records, not fitted calibrators.  The factor compiler fails
    closed until a validation-fitted artifact replaces the relevant entry.
    """

    return {
        "objectness": CalibrationArtifact.uncalibrated(
            head="objectness",
            class_vocabulary=("0", "1"),
            reason="No calibrated detection-probability model or validation artifact is fitted.",
        ),
        "category": CalibrationArtifact.uncalibrated(
            head="category",
            class_vocabulary=DEFAULT_CATEGORY_VOCABULARY,
            reason="No category calibration artifact fitted on validation sequences.",
        ),
        "color": CalibrationArtifact.uncalibrated(
            head="color",
            class_vocabulary=DEFAULT_COLOR_VOCABULARY,
            reason="No valid CO3D color-family supervision or calibration artifact is established.",
        ),
        "visibility": CalibrationArtifact.uncalibrated(
            head="visibility",
            class_vocabulary=VISIBILITY_VOCABULARY,
            reason="Visibility supervision is synthetic-only; no validation calibration artifact fitted.",
        ),
    }


def continuous_calibration_status() -> dict[str, dict[str, Any]]:
    """Status for heads whose calibration is distributional, not categorical.

    These entries are not factor calibration artifacts.  They record that Gaussian
    NLL/coverage calibration is required before a box, mask, or geometry claim.
    """

    common = {
        "status": "UNCALIBRATED_CONTINUOUS",
        "metrics": ["gaussian_nll", "coverage"],
        "fit_split": "none",
    }
    return {
        "box": {
            **common,
            "head": "box",
            "reason": "No box targets in the current Stage 1B manifest; no residual variance calibration.",
        },
        "mask": {
            **common,
            "head": "mask",
            "reason": "No validated CO3D mask targets in the current manifest; no soft-mask calibration.",
        },
        "geometry": {
            **common,
            "head": "geometry",
            "reason": "No held-out box residuals; geometry variance remains an uncalibrated measurement distribution.",
        },
    }


class CalibrationRegistry:
    """Small immutable-by-convention registry used by the factor compiler."""

    def __init__(self, artifacts: Mapping[str, CalibrationArtifact] | None = None) -> None:
        self._artifacts = dict(artifacts or default_calibration_artifacts())

    def get(self, head: str) -> CalibrationArtifact:
        try:
            return self._artifacts[head]
        except KeyError as exc:
            raise CalibrationError(f"no calibration artifact registered for head {head!r}") from exc

    def with_artifact(self, artifact: CalibrationArtifact) -> "CalibrationRegistry":
        updated = dict(self._artifacts)
        updated[artifact.head] = artifact
        return CalibrationRegistry(updated)

    def to_dict(self) -> dict[str, Any]:
        return {head: artifact.to_dict() for head, artifact in sorted(self._artifacts.items())}
