"""Metropolis-Hastings rejuvenation over the fixed-lag discrete state.

The proposal is the normative mixture: 0.7 single reassignment and 0.3
destination swap.  Proposal probabilities are summed over every move that
produces the same destination state; using only the selected move's
probability would break detailed balance.  A move never creates an
assignment, observation, or factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from rhan_atlas.errors import ValidationError

Destination = tuple[str, str | None]
DestinationGrid = tuple[tuple[Destination, ...], ...]
EntityGrid = tuple[tuple[str, ...], ...]


def _validate_destination(destination: Destination, where: str) -> None:
    if not isinstance(destination, tuple) or len(destination) != 2:
        raise ValidationError(f"{where}: destination must be (kind, entity_id)")
    kind, entity_id = destination
    if kind not in {"E", "B", "C"}:
        raise ValidationError(f"{where}: destination kind must be E, B, or C")
    if kind == "E":
        if not entity_id:
            raise ValidationError(f"{where}: entity destination needs an entity id")
    elif entity_id is not None:
        raise ValidationError(f"{where}: birth/clutter destination cannot name an entity")


@dataclass(frozen=True)
class LagState:
    """Discrete assignment state over the retained lag window."""

    epochs: tuple[int, ...]
    entity_ids: EntityGrid
    detection_ids: tuple[tuple[str, ...], ...]
    destinations: DestinationGrid

    def __post_init__(self) -> None:
        epochs = tuple(int(value) for value in self.epochs)
        entity_ids = tuple(tuple(str(value) for value in row) for row in self.entity_ids)
        detection_ids = tuple(tuple(str(value) for value in row) for row in self.detection_ids)
        destinations = tuple(tuple(value for value in row) for row in self.destinations)
        if not epochs:
            raise ValidationError("lag state must contain at least one epoch")
        if any(epochs[index] >= epochs[index + 1] for index in range(len(epochs) - 1)):
            raise ValidationError("lag epochs must be strictly increasing")
        if not (len(entity_ids) == len(detection_ids) == len(destinations) == len(epochs)):
            raise ValidationError("lag state rows must match the epoch count")
        for index, (entities, detections, row) in enumerate(
            zip(entity_ids, detection_ids, destinations)
        ):
            if len(entities) != len(set(entities)):
                raise ValidationError(f"epoch {index}: entity ids must be unique")
            if len(detections) != len(set(detections)):
                raise ValidationError(f"epoch {index}: detection ids must be unique")
            if len(row) != len(detections):
                raise ValidationError(f"epoch {index}: one destination per detection is required")
            used: set[str] = set()
            for detection, destination in zip(detections, row):
                _validate_destination(destination, f"epoch {index} detection {detection}")
                kind, entity_id = destination
                if kind == "E":
                    if entity_id not in entities:
                        raise ValidationError(
                            f"epoch {index}: destination entity {entity_id!r} is not active"
                        )
                    if entity_id in used:
                        raise ValidationError(
                            f"epoch {index}: entity {entity_id!r} receives more than one detection"
                        )
                    used.add(entity_id)
        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "entity_ids", entity_ids)
        object.__setattr__(self, "detection_ids", detection_ids)
        object.__setattr__(self, "destinations", destinations)

    @property
    def key(self) -> tuple:
        return (self.epochs, self.entity_ids, self.detection_ids, self.destinations)

    def copy(self) -> "LagState":
        return LagState(
            epochs=self.epochs,
            entity_ids=self.entity_ids,
            detection_ids=self.detection_ids,
            destinations=self.destinations,
        )


@dataclass(frozen=True)
class MHMove:
    kind: str
    epoch_index: int
    detection_indices: tuple[int, ...]
    destinations: tuple[Destination, ...]

    def __post_init__(self) -> None:
        if self.kind not in {"reassignment", "swap"}:
            raise ValidationError("MH move kind must be reassignment or swap")
        if self.kind == "reassignment" and len(self.detection_indices) != 1:
            raise ValidationError("a reassignment moves exactly one detection")
        if self.kind == "swap" and len(self.detection_indices) != 2:
            raise ValidationError("a swap moves exactly two detections")
        if len(self.detection_indices) != len(self.destinations):
            raise ValidationError("move destinations must match moved detections")


@dataclass(frozen=True)
class ProposedState:
    state: LagState
    log_probability: float
    moves: tuple[MHMove, ...]


@dataclass(frozen=True)
class MHStepResult:
    state: LagState
    kind: str | None
    move: MHMove | None
    accepted: bool
    moved: bool
    log_acceptance: float
    log_q_forward: float
    log_q_reverse: float


def _apply_move(state: LagState, move: MHMove) -> LagState:
    destinations = [list(row) for row in state.destinations]
    row = destinations[move.epoch_index]
    if move.kind == "reassignment":
        row[move.detection_indices[0]] = move.destinations[0]
    else:
        first, second = move.detection_indices
        row[first], row[second] = move.destinations[0], move.destinations[1]
    return LagState(
        epochs=state.epochs,
        entity_ids=state.entity_ids,
        detection_ids=state.detection_ids,
        destinations=tuple(tuple(value for value in item) for item in destinations),
    )


def feasible_moves(state: LagState) -> dict[str, tuple[MHMove, ...]]:
    reassignments: list[MHMove] = []
    swaps: list[MHMove] = []
    for epoch_index, (entities, detections, destinations) in enumerate(
        zip(state.entity_ids, state.detection_ids, state.destinations)
    ):
        used = {
            destination[1]
            for destination in destinations
            if destination[0] == "E"
        }
        for detection_index, current in enumerate(destinations):
            used_other = set(used)
            if current[0] == "E":
                used_other.discard(current[1])
            candidates: list[Destination] = [
                ("E", entity) for entity in entities if entity not in used_other
            ]
            candidates.extend([("B", None), ("C", None)])
            for candidate in candidates:
                if candidate == current:
                    continue
                reassignments.append(
                    MHMove(
                        kind="reassignment",
                        epoch_index=epoch_index,
                        detection_indices=(detection_index,),
                        destinations=(candidate,),
                    )
                )
        for first in range(len(detections)):
            if destinations[first][0] != "E":
                continue
            for second in range(first + 1, len(detections)):
                if destinations[second][0] != "E":
                    continue
                if destinations[first][1] == destinations[second][1]:
                    continue
                swaps.append(
                    MHMove(
                        kind="swap",
                        epoch_index=epoch_index,
                        detection_indices=(first, second),
                        destinations=(destinations[second], destinations[first]),
                    )
                )
    return {"reassignment": tuple(reassignments), "swap": tuple(swaps)}


def proposal_distribution(
    state: LagState, *, mix: Sequence[float] = (0.7, 0.3)
) -> dict[tuple, ProposedState]:
    """Return ``state_key -> (state, log q, moves producing it)``.

    Empty move sets contribute a self-transition with their mixture
    probability, so the proposal distribution always sums to one.
    """

    if len(mix) != 2 or any(not math.isfinite(value) or value < 0.0 for value in mix):
        raise ValidationError("mix must contain two finite non-negative entries")
    total_mix = math.fsum(float(value) for value in mix)
    if not math.isclose(total_mix, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValidationError("mix must sum to 1")
    moves_by_kind = feasible_moves(state)
    grouped: dict[tuple, tuple[LagState, list[MHMove], float]] = {}

    for kind, probability in zip(("reassignment", "swap"), mix):
        moves = moves_by_kind[kind]
        if not moves:
            key = state.key
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = (state, [], float(probability))
            else:
                grouped[key] = (existing[0], existing[1], existing[2] + float(probability))
            continue
        move_probability = float(probability) / len(moves)
        for move in moves:
            candidate = _apply_move(state, move)
            key = candidate.key
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = (candidate, [move], move_probability)
            else:
                grouped[key] = (existing[0], existing[1] + [move], existing[2] + move_probability)

    result: dict[tuple, ProposedState] = {}
    for key, (candidate, moves, probability) in grouped.items():
        if probability <= 0.0:
            continue
        result[key] = ProposedState(
            state=candidate,
            log_probability=math.log(probability),
            moves=tuple(moves),
        )
    return result


def mh_step(
    state: LagState,
    target_log_density: Callable[[LagState], float],
    *,
    rng_reassignment: np.random.Generator,
    rng_swap: np.random.Generator,
    mix: Sequence[float] = (0.7, 0.3),
) -> MHStepResult:
    if len(mix) != 2:
        raise ValidationError("mix must contain two entries")
    moves_by_kind = feasible_moves(state)
    draw = float(rng_reassignment.random())
    kind = "reassignment" if draw < float(mix[0]) else "swap"
    moves = moves_by_kind[kind]
    if not moves:
        return MHStepResult(
            state=state,
            kind=kind,
            move=None,
            accepted=False,
            moved=False,
            log_acceptance=-math.inf,
            log_q_forward=math.log(max(float(mix[0] if kind == "reassignment" else mix[1]), 1e-300)),
            log_q_reverse=math.log(max(float(mix[0] if kind == "reassignment" else mix[1]), 1e-300)),
        )

    generator = rng_reassignment if kind == "reassignment" else rng_swap
    selected = int(generator.integers(0, len(moves)))
    move = moves[selected]
    candidate = _apply_move(state, move)

    forward_distribution = proposal_distribution(state, mix=mix)
    reverse_distribution = proposal_distribution(candidate, mix=mix)
    forward = forward_distribution.get(candidate.key)
    reverse = reverse_distribution.get(state.key)
    if forward is None or reverse is None:
        return MHStepResult(
            state=state,
            kind=kind,
            move=move,
            accepted=False,
            moved=True,
            log_acceptance=-math.inf,
            log_q_forward=-math.inf if forward is None else forward.log_probability,
            log_q_reverse=-math.inf if reverse is None else reverse.log_probability,
        )

    log_acceptance = (
        float(target_log_density(candidate))
        - float(target_log_density(state))
        + reverse.log_probability
        - forward.log_probability
    )
    acceptance_draw = float(rng_reassignment.random())
    accepted = math.log(max(acceptance_draw, 1e-300)) < log_acceptance
    return MHStepResult(
        state=candidate if accepted else state,
        kind=kind,
        move=move,
        accepted=accepted,
        moved=True,
        log_acceptance=log_acceptance,
        log_q_forward=forward.log_probability,
        log_q_reverse=reverse.log_probability,
    )


@dataclass(frozen=True)
class RejuvenationResult:
    state: LagState
    steps: tuple[MHStepResult, ...]
    acceptance_rates: tuple[float, float]


def rejuvenate(
    state: LagState,
    target_log_density: Callable[[LagState], float],
    *,
    rng_reassignment: np.random.Generator,
    rng_swap: np.random.Generator,
    sweeps: int = 2,
    mix: Sequence[float] = (0.7, 0.3),
) -> RejuvenationResult:
    if not isinstance(sweeps, int) or isinstance(sweeps, bool) or sweeps < 0:
        raise ValidationError("sweeps must be a non-negative integer")
    current = state
    steps: list[MHStepResult] = []
    accepted = [0, 0]
    attempted = [0, 0]
    for _ in range(sweeps):
        step = mh_step(
            current,
            target_log_density,
            rng_reassignment=rng_reassignment,
            rng_swap=rng_swap,
            mix=mix,
        )
        steps.append(step)
        if step.moved:
            index = 0 if step.kind == "reassignment" else 1
            attempted[index] += 1
            accepted[index] += int(step.accepted)
        current = step.state
    rates = tuple(
        accepted[index] / attempted[index] if attempted[index] else 0.0 for index in range(2)
    )
    return RejuvenationResult(state=current, steps=tuple(steps), acceptance_rates=rates)


__all__ = [
    "LagState",
    "MHMove",
    "MHStepResult",
    "ProposedState",
    "RejuvenationResult",
    "feasible_moves",
    "mh_step",
    "proposal_distribution",
    "rejuvenate",
]
