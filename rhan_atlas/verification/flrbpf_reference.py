"""Independent exact FL-RBPF reference for small finite horizons.

This reference enumerates every assignment history for ``T <= 2`` and carries
dense Gaussian entity states with :mod:`rhan_atlas.verification.kalman_reference`.
It deliberately does not import the production UKF, particle, weight, or filter
modules.  It is an exact solution only for the small discrete problems it can
enumerate; it is not a general finite-horizon FL-RBPF solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import parse_problem
from rhan_atlas.inference.dispatch import enumerate_assignments
from rhan_atlas.verification.kalman_reference import (
    GaussianState,
    predict as kalman_predict,
    update as kalman_update,
)


def _logsumexp(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if value != -math.inf]
    if not vals:
        return -math.inf
    maximum = max(vals)
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in vals))


def _birth_state(mean: Sequence[float], sqrt_cov: np.ndarray) -> GaussianState:
    root = np.asarray(sqrt_cov, dtype=np.float64)
    return GaussianState(mean=np.asarray(mean, dtype=np.float64), covariance=root @ root.T)


@dataclass(frozen=True)
class ExactHypothesis:
    log_mass: float
    states: Mapping[str, GaussianState]
    existence: Mapping[str, bool]
    choices_history: tuple[tuple[tuple[str, int | None], ...], ...]
    entity_ids_history: tuple[tuple[str, ...], ...]
    detection_ids_history: tuple[tuple[str, ...], ...]
    states_history: tuple[Mapping[str, GaussianState], ...] = ()


@dataclass(frozen=True)
class ExactPosterior:
    log_partition: float
    hypotheses: tuple[ExactHypothesis, ...]
    normalised_weights: tuple[float, ...]
    detection_marginals: tuple[dict[str, dict[str, float]], ...]
    continuous_marginals: tuple[dict[str, tuple[np.ndarray, np.ndarray]], ...]

    @property
    def assignment_distribution(self) -> dict[tuple, float]:
        result: dict[tuple, float] = {}
        for hypothesis, weight in zip(self.hypotheses, self.normalised_weights):
            canonical = []
            for epoch_index, epoch_choices in enumerate(hypothesis.choices_history):
                active = hypothesis.entity_ids_history[epoch_index]
                epoch_canonical = []
                for choice in epoch_choices:
                    if choice[0] == "E":
                        entity = active[int(choice[1])]
                        label = "birth" if str(entity).startswith("b") else entity
                        epoch_canonical.append(("E", label))
                    elif choice[0] == "B":
                        epoch_canonical.append(("B", "birth"))
                    else:
                        epoch_canonical.append(("C", "clutter"))
                canonical.append(tuple(epoch_canonical))
            key = tuple(canonical)
            result[key] = result.get(key, 0.0) + weight
        return result

    def entity_marginal(self, epoch_index: int, entity_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        return self.continuous_marginals[epoch_index].get(entity_id)


def _evaluate_assignment(
    *,
    assignment,
    active_entities: tuple[str, ...],
    states: Mapping[str, GaussianState],
    existence: Mapping[str, bool],
    detections: Sequence[Any],
    model: Any,
    epoch: int,
) -> tuple[float, dict[str, GaussianState], dict[str, bool], list[str], set[str]]:
    new_states = dict(states)
    new_existence = dict(existence)
    births: list[str] = []
    used: set[str] = set()
    log_joint = float(assignment.log_weight)

    for index, detection in enumerate(detections):
        choice = assignment.choices[index]
        kind = choice[0]
        logvar = detection.geometry_logvar
        if isinstance(logvar, (int, float)):
            covariance = np.diag(np.full(4, float(np.exp(logvar))))
        else:
            covariance = np.diag(np.exp(np.asarray(logvar, dtype=np.float64)))
        if kind == "E":
            entity_id = active_entities[int(choice[1])]
            used.add(entity_id)
            result = kalman_update(new_states[entity_id], detection.geometry, covariance)
            new_states[entity_id] = result.state
            log_joint += float(detection.detector_log_mark) + float(result.log_likelihood)
        elif kind == "B":
            entity_id = f"b{epoch}_{detection.detection_id}"
            births.append(entity_id)
            parent = _birth_state(model.birth_prior_mean, model.birth_prior_sqrt_cov)
            if detection.birth_prior_mean is not None:
                parent = _birth_state(
                    detection.birth_prior_mean, detection.birth_prior_sqrt_cov
                )
            result = kalman_update(parent, detection.geometry, covariance)
            new_states[entity_id] = result.state
            new_existence[entity_id] = True
            log_joint += (
                float(detection.detector_log_mark)
                + float(result.log_likelihood)
                + float(model.birth_existence_log_probability)
            )
        elif kind == "C":
            density = (
                detection.clutter_log_density
                if detection.clutter_log_density is not None
                else model.clutter_log_density
            )
            log_joint += float(detection.clutter_detector_log_mark) + float(density)
        else:
            raise ValidationError(f"unknown assignment choice {choice!r}")

    missed = tuple(entity for entity in active_entities if entity not in used)
    log_joint += len(missed) * float(model.miss_log_probability)
    return log_joint, new_states, new_existence, births, used


def exact_posterior(
    *,
    initial_entities: Sequence[Any],
    observations: Sequence[Any],
    model: Any,
    assignment_cap: int = 256,
) -> ExactPosterior:
    if len(observations) > 2:
        raise ValidationError("exact reference supports at most two epochs")
    hypotheses: list[ExactHypothesis] = [
        ExactHypothesis(
            log_mass=0.0,
            states={
                entity.entity_id: GaussianState(
                    mean=np.asarray(entity.mean, dtype=np.float64),
                    covariance=np.asarray(entity.sqrt_cov, dtype=np.float64)
                    @ np.asarray(entity.sqrt_cov, dtype=np.float64).T,
                )
                for entity in initial_entities
            },
            existence={entity.entity_id: True for entity in initial_entities},
            choices_history=(),
            entity_ids_history=(),
            detection_ids_history=(),
            states_history=(),
        )
    ]

    previous_timestamp = None
    for observation in observations:
        dt = 0.0 if previous_timestamp is None else (observation.timestamp_ns - previous_timestamp) / 1e9
        if dt < 0:
            raise ValidationError("timestamps must be non-decreasing")
        previous_timestamp = observation.timestamp_ns

        expanded: list[ExactHypothesis] = []
        for hypothesis in hypotheses:
            states = {
                entity_id: kalman_predict(
                    state,
                    dt,
                    q_pos=model.q_pos,
                    q_vel=model.q_vel,
                    half_life_s=model.half_life_s,
                )
                for entity_id, state in hypothesis.states.items()
            }
            active = tuple(sorted(entity for entity, present in hypothesis.existence.items() if present))
            assoc_rows = []
            for detection in observation.detections:
                masses = list(detection.association_log_masses)
                if len(masses) != len(active):
                    masses = [model.default_association_log_mass] * len(active)
                assoc_rows.append(masses)
            problem = parse_problem(
                {
                    "n_entities": len(active),
                    "entity_ids": list(active),
                    "n_detections": len(observation.detections),
                    "detection_ids": [d.detection_id for d in observation.detections],
                    "association_log_masses": assoc_rows,
                    "birth_log_masses": [d.birth_log_mass for d in observation.detections],
                    "clutter_log_masses": [d.clutter_log_mass for d in observation.detections],
                    "existence": [True] * len(active),
                    "base_log_mass": 0.0,
                }
            )
            result = enumerate_assignments(problem, assignment_cap=assignment_cap)
            if result.assignments_evaluated == 0:
                continue
            for assignment in result.assignments:
                log_joint, new_states, new_existence, births, _ = _evaluate_assignment(
                    assignment=assignment,
                    active_entities=active,
                    states=states,
                    existence=hypothesis.existence,
                    detections=observation.detections,
                    model=model,
                    epoch=observation.epoch,
                )
                if log_joint == -math.inf:
                    continue
                expanded.append(
                    ExactHypothesis(
                        log_mass=hypothesis.log_mass + log_joint,
                        states=new_states,
                        existence=new_existence,
                        choices_history=hypothesis.choices_history
                        + (tuple(assignment.choices),),
                        entity_ids_history=hypothesis.entity_ids_history + (active,),
                        detection_ids_history=hypothesis.detection_ids_history
                        + (tuple(d.detection_id for d in observation.detections),),
                        states_history=hypothesis.states_history + (new_states,),
                    )
                )
        if not expanded:
            raise ValidationError("exact reference found no feasible history")
        hypotheses = expanded

    log_partition = _logsumexp(hypothesis.log_mass for hypothesis in hypotheses)
    if log_partition == -math.inf:
        raise ValidationError("exact reference has zero posterior mass")
    weights = [math.exp(h.log_mass - log_partition) for h in hypotheses]
    total = math.fsum(weights)
    weights = [weight / total for weight in weights]

    detection_marginals: list[dict[str, dict[str, float]]] = []
    for epoch_index, observation in enumerate(observations):
        marginals = {
            detection.detection_id: {}
            for detection in observation.detections
        }
        for hypothesis, weight in zip(hypotheses, weights):
            active = hypothesis.entity_ids_history[epoch_index]
            for detection_index, detection in enumerate(observation.detections):
                choice = hypothesis.choices_history[epoch_index][detection_index]
                if choice[0] == "E":
                    entity = active[int(choice[1])]
                    label = "birth" if str(entity).startswith("b") else entity
                elif choice[0] == "B":
                    label = "birth"
                else:
                    label = "clutter"
                marginals[detection.detection_id][label] = (
                    marginals[detection.detection_id].get(label, 0.0) + weight
                )
        detection_marginals.append(marginals)

    continuous_marginals: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    for epoch_index, observation in enumerate(observations):
        entities = sorted(
            {
                entity_id
                for hypothesis in hypotheses
                for entity_id in hypothesis.entity_ids_history[epoch_index]
            }
        )
        marginals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for entity_id in entities:
            relevant = [
                (hypothesis, weight)
                for hypothesis, weight in zip(hypotheses, weights)
                if epoch_index < len(hypothesis.states_history)
                and entity_id in hypothesis.states_history[epoch_index]
            ]
            total_weight = math.fsum(weight for _, weight in relevant)
            if total_weight <= 0.0:
                continue
            mean = np.zeros(8)
            for hypothesis, weight in relevant:
                mean += (weight / total_weight) * hypothesis.states_history[epoch_index][entity_id].mean
            covariance = np.zeros((8, 8))
            for hypothesis, weight in relevant:
                state = hypothesis.states_history[epoch_index][entity_id]
                deviation = state.mean - mean
                covariance += (weight / total_weight) * (
                    state.covariance + np.outer(deviation, deviation)
                )
            marginals[entity_id] = (mean, covariance)
        continuous_marginals.append(marginals)

    return ExactPosterior(
        log_partition=log_partition,
        hypotheses=tuple(hypotheses),
        normalised_weights=tuple(weights),
        detection_marginals=tuple(detection_marginals),
        continuous_marginals=tuple(continuous_marginals),
    )


__all__ = ["ExactHypothesis", "ExactPosterior", "exact_posterior"]
