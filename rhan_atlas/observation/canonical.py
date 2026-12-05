"""Deterministic observation canonicalization.

Rules follow ``04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md``:

* payload identity + same acquisition id => exact retransmission, collapse to one
  canonical witness;
* same decoded content, different acquisition id => two records and a
  ``same_content`` relation with dependence ``unknown``;
* missing provenance is retained as its own record and never given a fabricated
  group.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Iterable

from rhan_atlas.contracts import NestedRecord, ObservationRecord
from rhan_atlas.errors import SchemaError
from rhan_atlas.observation.manager import RHAN_NAMESPACE


@dataclass(frozen=True)
class CanonicalObservation(NestedRecord):
    canonical_id: str
    observation_id: str
    acquisition_id: str | None
    content_sha256: str
    canonical_rank: int
    duplicate_of: str | None
    exact_retransmission: bool
    provenance_group: str | None
    trusted_provenance: bool


@dataclass(frozen=True)
class CanonicalRelation(NestedRecord):
    relation_id: str
    relation_type: str
    observation_ids: tuple[str, ...]
    dependence: str
    same_acquisition: bool


@dataclass(frozen=True)
class CanonicalSet(NestedRecord):
    representatives: tuple[CanonicalObservation, ...]
    observations: tuple[CanonicalObservation, ...]
    relations: tuple[CanonicalRelation, ...]


def _canonical_id(representative: ObservationRecord) -> str:
    return str(
        uuid.uuid5(
            RHAN_NAMESPACE,
            "canonical|"
            + representative.observation_id
            + "|"
            + representative.content_sha256,
        )
    )


def canonicalize(records: Iterable[ObservationRecord]) -> CanonicalSet:
    """Return deterministic representatives and non-physical relations."""

    ordered = list(records)
    if not all(isinstance(record, ObservationRecord) for record in ordered):
        raise SchemaError("canonicalize accepts ObservationRecord instances")
    ordered.sort(key=lambda record: record.observation_id)

    # Group one capture's identical decoded content.  Payload equality is the
    # usual retransmission signal, but P-02 also requires same pixels + same
    # acquisition id to produce one witness when the received payload is
    # re-encoded.  A missing acquisition id is never merged with another missing
    # id: each is its own unknown-provenance record.
    groups: dict[tuple[str, str], list[ObservationRecord]] = {}
    for record in ordered:
        acquisition_key = record.acquisition_id or f"unknown:{record.observation_id}"
        groups.setdefault((acquisition_key, record.content_sha256), []).append(record)

    observations: list[CanonicalObservation] = []
    representatives: list[CanonicalObservation] = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda record: record.observation_id)
        representative = members[0]
        canonical_id = _canonical_id(representative)
        for rank, member in enumerate(members):
            is_duplicate = rank > 0
            exact_retransmission = is_duplicate and member.payload_sha256 == representative.payload_sha256
            item = CanonicalObservation(
                canonical_id=canonical_id,
                observation_id=member.observation_id,
                acquisition_id=member.acquisition_id,
                content_sha256=member.content_sha256,
                canonical_rank=rank,
                duplicate_of=None if not is_duplicate else representative.observation_id,
                exact_retransmission=exact_retransmission,
                provenance_group=member.provenance_group,
                trusted_provenance=member.trusted_provenance,
            )
            observations.append(item)
            if rank == 0:
                representatives.append(item)

    observations.sort(key=lambda item: (item.canonical_id, item.canonical_rank))
    representatives.sort(key=lambda item: item.canonical_id)

    # Same decoded pixels across distinct witnesses are never merged.  They are
    # recorded as a same_content relation with dependence unknown unless a
    # verified shared-acquisition certificate is later supplied by SS5.
    by_content: dict[str, list[CanonicalObservation]] = {}
    for item in representatives:
        by_content.setdefault(item.content_sha256, []).append(item)
    relations: list[CanonicalRelation] = []
    for content_hash in sorted(by_content):
        members = sorted(by_content[content_hash], key=lambda item: item.observation_id)
        if len(members) < 2:
            continue
        acquisition_ids = {item.acquisition_id for item in members}
        same_acquisition = len(acquisition_ids) == 1 and None not in acquisition_ids
        relation = CanonicalRelation(
            relation_id=str(
                uuid.uuid5(
                    RHAN_NAMESPACE,
                    "same_content|" + content_hash + "|" + "|".join(m.observation_id for m in members),
                )
            ),
            relation_type="same_content",
            observation_ids=tuple(item.observation_id for item in members),
            dependence="unknown",
            same_acquisition=same_acquisition,
        )
        relations.append(relation)
    relations.sort(key=lambda relation: relation.relation_id)

    return CanonicalSet(
        representatives=tuple(representatives),
        observations=tuple(observations),
        relations=tuple(relations),
    )


__all__ = [
    "CanonicalObservation",
    "CanonicalRelation",
    "CanonicalSet",
    "canonicalize",
]
