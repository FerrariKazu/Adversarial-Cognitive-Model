"""Immutable enumeration result and posterior summaries."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional

from rhan_atlas.inference.assignment import (
    Assignment,
    AssignmentProblem,
    exp_or_inf,
    logsumexp,
)


@dataclass(frozen=True)
class EnumerationResult:
    method: str
    status: str
    complete: bool
    exhaustive: bool
    stop_reason: str | None
    assignments: tuple[Assignment, ...]
    n_max: int
    n_assignments_possible: int
    assignment_cap: int
    assignments_evaluated: int
    search_nodes_expanded: int
    tail_bound: float | None
    residual_mass_bound: float | None
    log_residual_mass_bound: float | None
    log_partition_enumerated: float
    log_partition: float | None
    posterior_status: str
    frontier_nodes: tuple[Mapping[str, Any], ...] = ()
    closed_nodes: int = 0
    notes: tuple[str, ...] = ()
    problem: AssignmentProblem | None = None

    @property
    def assignments_retained(self) -> int:
        return len(self.assignments)

    @property
    def assignments_completed(self) -> int:
        return self.assignments_evaluated

    @property
    def structural_enumeration_complete(self) -> bool:
        """Whether every structurally feasible assignment was enumerated."""

        return self.exhaustive

    @property
    def posterior_mass_complete(self) -> bool:
        """Whether omitted posterior mass is certified within tolerance.

        This is intentionally distinct from structural enumeration completeness:
        zero-mass structural assignments may be omitted while the posterior-mass
        certificate remains complete (for example ``residual_mass_bound == 0``).
        """

        return self.complete

    @property
    def positive_mass_assignments_retained(self) -> int:
        return sum(1 for assignment in self.assignments if assignment.log_weight != -math.inf)

    @property
    def zero_mass_assignments_retained(self) -> int:
        return sum(1 for assignment in self.assignments if assignment.log_weight == -math.inf)

    @property
    def n_feasible_assignments(self) -> int:
        return self.n_assignments_possible

    @property
    def n_assignments(self) -> int:
        return len(self.assignments)

    @property
    def assignment_tail_bound(self) -> float | None:
        return self.tail_bound

    @property
    def weights(self) -> tuple[float, ...]:
        return self.normalized_weights()

    @property
    def assignment_probabilities(self) -> tuple[float, ...]:
        return self.normalized_weights()

    @property
    def posterior_assignment(self) -> tuple[float, ...]:
        return self.normalized_weights()

    @property
    def log_Z(self) -> float | None:
        return self.log_partition

    @property
    def logZ(self) -> float | None:
        return self.log_partition

    @property
    def partition(self) -> float | None:
        return None if self.log_partition is None else exp_or_inf(self.log_partition)

    @property
    def best_assignment(self) -> Assignment | None:
        return self.map_assignment

    @property
    def unnormalized_weights(self) -> tuple[float, ...]:
        return tuple(
            0.0 if assignment.log_weight == -math.inf else exp_or_inf(assignment.log_weight)
            for assignment in self.assignments
        )

    @property
    def log_weights(self) -> tuple[float, ...]:
        return tuple(assignment.log_weight for assignment in self.assignments)

    @property
    def assignments_by_id(self) -> Dict[str, Assignment]:
        return {assignment.assignment_id: assignment for assignment in self.assignments}

    def normalized_weights(self) -> tuple[float, ...]:
        log_z = self.log_partition_enumerated
        if log_z == -math.inf:
            return tuple(0.0 for _ in self.assignments)
        return tuple(
            0.0 if assignment.log_weight == -math.inf else math.exp(assignment.log_weight - log_z)
            for assignment in self.assignments
        )

    @property
    def probabilities(self) -> tuple[float, ...]:
        return self.normalized_weights()

    @property
    def normalized_log_weights(self) -> tuple[float, ...]:
        log_z = self.log_partition_enumerated
        if log_z == -math.inf:
            return tuple(-math.inf for _ in self.assignments)
        return tuple(
            -math.inf if assignment.log_weight == -math.inf else assignment.log_weight - log_z
            for assignment in self.assignments
        )

    @property
    def map_index(self) -> int | None:
        for index, assignment in enumerate(self.assignments):
            if assignment.log_weight != -math.inf:
                return index
        return None

    @property
    def map_assignment(self) -> Assignment | None:
        index = self.map_index
        return None if index is None else self.assignments[index]

    @property
    def map_log_weight(self) -> float | None:
        assignment = self.map_assignment
        return None if assignment is None else assignment.log_weight

    def detection_marginals(self, problem: AssignmentProblem) -> Dict[str, Dict[str, float]]:
        probabilities = self.normalized_weights()
        result: Dict[str, Dict[str, float]] = {}
        for detection_index, detection_id in enumerate(problem.detection_ids):
            marg: Dict[str, float] = {entity_id: 0.0 for entity_id in problem.entity_ids}
            marg["birth"] = 0.0
            marg["clutter"] = 0.0
            for assignment, probability in zip(self.assignments, probabilities):
                choice = assignment.choices[detection_index]
                if choice[0] == "E":
                    marg[problem.entity_ids[int(choice[1])]] += probability
                elif choice[0] == "B":
                    marg["birth"] += probability
                elif choice[0] == "C":
                    marg["clutter"] += probability
            result[detection_id] = marg
        return result

    def missed_entity_marginals(self, problem: AssignmentProblem) -> Dict[str, float]:
        probabilities = self.normalized_weights()
        result: Dict[str, float] = {entity_id: 0.0 for entity_id in problem.entity_ids}
        for assignment, probability in zip(self.assignments, probabilities):
            for entity_id in assignment.missed_entities:
                result[entity_id] += probability
        return result

    def marginals(self, problem: AssignmentProblem) -> Dict[str, Any]:
        return {
            "assignments": list(self.normalized_weights()),
            "detections": self.detection_marginals(problem),
            "missed_entities": self.missed_entity_marginals(problem),
        }

    def to_dict(self, problem: AssignmentProblem | None = None) -> Dict[str, Any]:
        problem = problem or self.problem
        probabilities = self.normalized_weights()
        result: Dict[str, Any] = {
            "method": self.method,
            "status": self.status,
            "complete": self.complete,
            "exhaustive": self.exhaustive,
            "stop_reason": self.stop_reason,
            "n_max": self.n_max,
            "n_assignments": self.n_assignments,
            "n_assignments_possible": self.n_assignments_possible,
            "assignments_evaluated": self.assignments_evaluated,
            "assignments_retained": self.assignments_retained,
            "positive_mass_assignments_retained": self.positive_mass_assignments_retained,
            "zero_mass_assignments_retained": self.zero_mass_assignments_retained,
            "structural_enumeration_complete": self.structural_enumeration_complete,
            "posterior_mass_complete": self.posterior_mass_complete,
            "assignment_cap": self.assignment_cap,
            "search_nodes_expanded": self.search_nodes_expanded,
            "tail_bound": self.tail_bound,
            "assignment_tail_bound": self.tail_bound,
            "residual_mass_bound": self.residual_mass_bound,
            "log_residual_mass_bound": self.log_residual_mass_bound,
            "log_partition_enumerated": self.log_partition_enumerated,
            "log_partition": self.log_partition,
            "log_Z": self.log_partition,
            "logZ": self.log_partition,
            "partition": None if self.log_partition is None else exp_or_inf(self.log_partition),
            "posterior_status": self.posterior_status,
            "assignments": [assignment.to_dict() for assignment in self.assignments],
            "log_weights": list(self.log_weights),
            "normalized_log_weights": list(self.normalized_log_weights),
            "weights": list(probabilities),
            "probabilities": list(probabilities),
            "normalized_weights": list(probabilities),
            "unnormalized_weights": [
                0.0 if assignment.log_weight == -math.inf else exp_or_inf(assignment.log_weight)
                for assignment in self.assignments
            ],
            "assignments_by_id": {
                assignment.assignment_id: assignment.to_dict() for assignment in self.assignments
            },
            "map_index": self.map_index,
            "map_assignment": None if self.map_assignment is None else self.map_assignment.to_dict(),
            "best_assignment": None if self.map_assignment is None else self.map_assignment.to_dict(),
            "map_log_weight": self.map_log_weight,
            "posterior_assignment": list(probabilities),
            "posterior_assignments": list(probabilities),
            "assignment_probabilities": list(probabilities),
            "assignment_marginals": list(probabilities),
            "factor_contributions": [
                assignment.factor_contributions() for assignment in self.assignments
            ],
            "frontier_nodes": [dict(node) for node in self.frontier_nodes],
            "closed_nodes": self.closed_nodes,
            "notes": list(self.notes),
        }
        if problem is not None:
            marginals = self.marginals(problem)
            result["marginals"] = marginals
            result["detection_marginals"] = marginals["detections"]
            result["missed_entity_marginals"] = marginals["missed_entities"]
            result["existence_posterior"] = [
                {"existence": list(problem.existence), "probability": 1.0 if self.assignments else 0.0}
            ]
            result["posterior_xi"] = [1.0 if self.assignments else 0.0]
            result["xi_marginals"] = [
                1.0 if active and self.assignments else 0.0 for active in problem.existence
            ]
        payload = {
            "method": self.method,
            "status": self.status,
            "complete": self.complete,
            "exhaustive": self.exhaustive,
            "log_partition_enumerated": self.log_partition_enumerated,
            "assignments": [
                {
                    "choices": [list(choice) for choice in assignment.choices],
                    "log_weight": assignment.log_weight,
                }
                for assignment in self.assignments
            ],
        }
        result["hash"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return result

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def build_result(
    *,
    method: str,
    status: str,
    complete: bool,
    exhaustive: bool,
    stop_reason: str | None,
    assignments: Iterable[Assignment],
    n_max: int,
    n_assignments_possible: int,
    assignment_cap: int,
    assignments_evaluated: int,
    search_nodes_expanded: int = 0,
    tail_bound: float | None = None,
    residual_mass_bound: float | None = None,
    log_residual_mass_bound: float | None = None,
    log_partition: float | None = None,
    frontier_nodes: Iterable[Mapping[str, Any]] = (),
    closed_nodes: int = 0,
    notes: Iterable[str] = (),
    problem: AssignmentProblem | None = None,
) -> EnumerationResult:
    ordered = sorted(assignments, key=lambda item: (-item.log_weight, item.signature))
    ranked = tuple(assignment.with_rank(index) for index, assignment in enumerate(ordered))
    log_z = logsumexp(assignment.log_weight for assignment in ranked)
    if exhaustive and complete:
        exact_log_partition: float | None = log_z
        posterior_status = "EXACT"
    elif complete:
        exact_log_partition = None
        posterior_status = "CERTIFIED_TAIL"
    else:
        exact_log_partition = None
        posterior_status = "INCOMPLETE"
    return EnumerationResult(
        method=method,
        status=status,
        complete=complete,
        exhaustive=exhaustive,
        stop_reason=stop_reason,
        assignments=ranked,
        n_max=n_max,
        n_assignments_possible=n_assignments_possible,
        assignment_cap=assignment_cap,
        assignments_evaluated=assignments_evaluated,
        search_nodes_expanded=search_nodes_expanded,
        tail_bound=tail_bound,
        residual_mass_bound=residual_mass_bound,
        log_residual_mass_bound=log_residual_mass_bound,
        log_partition_enumerated=log_z,
        log_partition=exact_log_partition,
        posterior_status=posterior_status,
        frontier_nodes=tuple(dict(node) for node in frontier_nodes),
        closed_nodes=closed_nodes,
        notes=tuple(notes),
        problem=problem,
    )


__all__ = ["EnumerationResult", "build_result"]
