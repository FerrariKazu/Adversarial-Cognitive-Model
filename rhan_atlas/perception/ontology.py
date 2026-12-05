"""Binding visual ontology for Wave 3.

The vocabulary is deliberately closed.  Unsupported propositions are rejected
rather than mapped onto a nearby head or an older ontology revision.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

ONTOLOGY_VERSION = "visual-ontology-v1"
DEFAULT_CATEGORY_VOCABULARY = ("apple", "banana", "bottle", "unknown", "other")
DEFAULT_COLOR_VOCABULARY = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "brown",
    "black",
    "white",
    "gray",
    "unknown",
)
VISIBILITY_VOCABULARY = ("visible", "partial", "occluded", "outside_fov")
BINARY_VOCABULARY = ("0", "1")


class UnsupportedProposition(ValueError):
    """Raised when a proposition is absent or not compilable in Wave 3."""


@dataclass(frozen=True)
class PropositionSpec:
    name: str
    states: tuple[str, ...]
    scope: str
    measurement_source: str
    compilable: bool
    wave3_note: str


PROPOSITIONS = MappingProxyType(
    {
        "entity_present": PropositionSpec(
            "entity_present",
            BINARY_VOCABULARY,
            "entity, epoch",
            "detection + visibility + existence model",
            False,
            "Wave 3 has no calibrated existence model; objectness is not existence.",
        ),
        "category": PropositionSpec(
            "category",
            DEFAULT_CATEGORY_VOCABULARY,
            "entity, epoch",
            "category head",
            True,
            "Requires a category calibration artifact fitted on validation sequences.",
        ),
        "color_family": PropositionSpec(
            "color_family",
            DEFAULT_COLOR_VOCABULARY,
            "entity, epoch",
            "color head",
            True,
            "No valid CO3D color target is established; calibration is required.",
        ),
        "visibility": PropositionSpec(
            "visibility",
            VISIBILITY_VOCABULARY,
            "entity, epoch",
            "visibility head + mask",
            True,
            "Visibility supervision is synthetic-only in the current approved data.",
        ),
        "image_geometry": PropositionSpec(
            "image_geometry",
            (),
            "entity, epoch",
            "box/mask heads + variance",
            False,
            "Compiled as a continuous measurement distribution, not a finite factor.",
        ),
        "image_motion": PropositionSpec(
            "image_motion",
            (),
            "entity, epoch",
            "frame-to-frame state",
            False,
            "Requires temporal state and is outside Wave 3.",
        ),
        "same_entity": PropositionSpec(
            "same_entity",
            BINARY_VOCABULARY,
            "detection pair",
            "association features",
            True,
            "Only caller-supplied calibrated log-likelihood ratios are accepted.",
        ),
        "spatial_relation": PropositionSpec(
            "spatial_relation",
            ("left_of", "above", "overlap", "inside", "occludes"),
            "entity pair, epoch",
            "geometry + relation head",
            False,
            "No relation head or calibrated relation target is implemented in Wave 3.",
        ),
    }
)

CATEGORICAL_PROPOSITIONS = frozenset({"category", "color_family", "visibility"})
HEAD_TO_PROPOSITION = MappingProxyType(
    {
        "category": "category",
        "color": "color_family",
        "visibility": "visibility",
    }
)
SUPPORTED_HEADS = tuple(HEAD_TO_PROPOSITION)


def validate_ontology_version(version: str) -> str:
    if version != ONTOLOGY_VERSION:
        raise UnsupportedProposition(
            f"ontology version {version!r} is not {ONTOLOGY_VERSION!r}; "
            "older measurements may not be silently reinterpreted"
        )
    return version


def get_proposition(name: str) -> PropositionSpec:
    try:
        return PROPOSITIONS[name]
    except KeyError as exc:
        raise UnsupportedProposition(f"proposition {name!r} is not in {ONTOLOGY_VERSION}") from exc


def state_vocabulary(name: str) -> tuple[str, ...]:
    spec = get_proposition(name)
    if not spec.states:
        raise UnsupportedProposition(f"proposition {name!r} is continuous, not categorical")
    return spec.states


def require_compilable(name: str) -> PropositionSpec:
    spec = get_proposition(name)
    if not spec.compilable:
        raise UnsupportedProposition(f"{name}: {spec.wave3_note}")
    if name == "entity_present":
        raise UnsupportedProposition(
            "entity_present requires a calibrated detection-probability, visibility, "
            "and existence model; objectness alone is insufficient"
        )
    return spec


def require_ontology_vocabulary(name: str, vocabulary: tuple[str, ...]) -> tuple[str, ...]:
    expected = state_vocabulary(name)
    if tuple(vocabulary) != expected:
        raise UnsupportedProposition(
            f"{name} vocabulary {vocabulary!r} does not match {expected!r} in {ONTOLOGY_VERSION}"
        )
    return expected
