"""Best-first branch-and-bound for non-additive assignment factors.

The frontier is disjoint: every node owns exactly the completions that agree
with its fixed choices.  Residual probability mass is certified by summing
admissible upper bounds over the unexpanded frontier, closed nodes, and
evaluated-but-not-retained leaves.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import (
    Assignment,
    AssignmentProblem,
    Choice,
    count_possible,
    evaluate_factors,
    exp_or_inf,
    logaddexp,
    logsumexp,
    parse_problem,
)
from rhan_atlas.inference.result import EnumerationResult, build_result

_TOL = 1e-12


@dataclass(frozen=True)
class _Node:
    fixed: tuple[tuple[int, Choice], ...]
    remaining: tuple[int, ...]
    used_mask: int
    n_completions: int
    ub_add: float
    ub_joint: float
    log_ub: float
    log_u_sum: float
    signature: tuple[Any, ...]
    assignment: Assignment | None = None
    bound_violation: bool = False

    @property
    def is_leaf(self) -> bool:
        return self.assignment is not None


def _bit_positions(problem: AssignmentProblem) -> dict[int, int]:
    return {entity: bit for bit, entity in enumerate(problem.active_indices)}


def _used_mask(problem: AssignmentProblem, fixed: Iterable[tuple[int, Choice]]) -> int:
    bits = _bit_positions(problem)
    mask = 0
    for _detection, choice in fixed:
        if choice[0] == "E" and choice[1] is not None:
            mask |= 1 << bits[int(choice[1])]
    return mask


def _unused_entities(problem: AssignmentProblem, used_mask: int) -> list[int]:
    return [
        entity
        for entity in problem.active_indices
        if not (used_mask & (1 << _bit_positions(problem)[entity]))
    ]


def _partial_context(
    problem: AssignmentProblem,
    fixed: tuple[tuple[int, Choice], ...],
    remaining: tuple[int, ...],
    used_mask: int,
) -> dict[str, Any]:
    choices: list[Any] = [None] * problem.n_detections
    fixed_map = dict(fixed)
    for detection, choice in fixed:
        choices[detection] = tuple(choice)
    used = _unused_entities(problem, used_mask)
    unused = [problem.entity_ids[entity] for entity in used]
    fixed_ids = {
        problem.detection_ids[detection]: (
            problem.entity_ids[int(choice[1])] if choice[0] == "E" else None
        )
        for detection, choice in fixed
    }
    return {
        "partial": True,
        "existence": list(problem.existence),
        "choices": choices,
        "fixed": {problem.detection_ids[i]: list(choice) for i, choice in fixed},
        "fixed_detection_to_entity": fixed_ids,
        "unassigned_detections": [problem.detection_ids[i] for i in remaining],
        "unused_entities": unused,
        "used_entities": [
            problem.entity_ids[entity]
            for entity in problem.active_indices
            if entity not in used
        ],
        "n_entities": problem.n_entities,
        "n_detections": problem.n_detections,
        "entity_ids": list(problem.entity_ids),
        "detection_ids": list(problem.detection_ids),
    }


def _joint_upper_bound(problem: AssignmentProblem, context: Mapping[str, Any]) -> float | None:
    values: list[float] = []
    for factor in problem.joint_factors:
        bound = factor.bound(context)
        if bound is None or bound == -math.inf:
            return None
        values.append(bound)
    return _sum(values)


def _node_bounds(
    problem: AssignmentProblem,
    fixed: tuple[tuple[int, Choice], ...],
    remaining: tuple[int, ...],
    used_mask: int,
) -> tuple[float, float, int] | None:
    """Return ``(ub_add, ub_joint, n_completions)`` or ``None`` without a bound."""

    fixed_logs = [problem.edge_log_mass(detection, choice) for detection, choice in fixed]
    residual_maxima: list[float] = []
    used_entities = [
        entity for entity in problem.active_indices
        if used_mask & (1 << _bit_positions(problem)[entity])
    ]
    for detection in remaining:
        choices = problem.structural_choices(detection, used_entities)
        if not choices:
            # Structurally empty subproblem: no residual probability mass and
            # no joint-factor upper bound is needed.
            return -math.inf, 0.0, 0
        residual_maxima.append(max(problem.edge_log_mass(detection, choice) for choice in choices))
    ub_add = _sum(
        [
            problem.base_log_mass,
            problem.existence_log_mass,
            *fixed_logs,
            *residual_maxima,
        ]
    )
    context = _partial_context(problem, fixed, remaining, used_mask)
    ub_joint = _joint_upper_bound(problem, context)
    if ub_joint is None:
        return None
    completions = count_possible(problem, remaining, _used_entities_from_mask(problem, used_mask))
    return ub_add, ub_joint, completions


def _sum(values: Iterable[float]) -> float:
    vals = list(values)
    if any(value == -math.inf for value in vals):
        return -math.inf
    return math.fsum(vals)


def _used_entities_from_mask(problem: AssignmentProblem, used_mask: int) -> tuple[int, ...]:
    return tuple(
        entity
        for entity in problem.active_indices
        if used_mask & (1 << _bit_positions(problem)[entity])
    )


def _make_node(
    problem: AssignmentProblem,
    fixed: tuple[tuple[int, Choice], ...],
    remaining: tuple[int, ...],
    used_mask: int,
) -> _Node | None:
    if not remaining:
        choices = [choice for _detection, choice in sorted(fixed)]
        assignment = evaluate_factors(problem, choices)
        context = _partial_context(problem, fixed, remaining, used_mask)
        declared_joint = _joint_upper_bound(problem, context)
        if declared_joint is None:
            return None
        violation = assignment.joint_log_mass > declared_joint + _TOL
        signature = (tuple(fixed), ("leaf",))
        return _Node(
            fixed=fixed,
            remaining=(),
            used_mask=used_mask,
            n_completions=1,
            ub_add=assignment.additive_log_mass,
            ub_joint=assignment.joint_log_mass,
            log_ub=assignment.log_weight,
            log_u_sum=assignment.log_weight,
            signature=signature,
            assignment=assignment,
            bound_violation=violation,
        )
    bounds = _node_bounds(problem, fixed, remaining, used_mask)
    if bounds is None:
        return None
    ub_add, ub_joint, completions = bounds
    log_ub = _sum([ub_add, ub_joint])
    log_u_sum = (
        -math.inf
        if log_ub == -math.inf or completions == 0
        else math.log(completions) + log_ub
    )
    if completions == 0:
        ub_add = -math.inf
        ub_joint = 0.0
    signature = (tuple(fixed), tuple(remaining))
    return _Node(
        fixed=fixed,
        remaining=remaining,
        used_mask=used_mask,
        n_completions=completions,
        ub_add=ub_add,
        ub_joint=ub_joint,
        log_ub=log_ub,
        log_u_sum=log_u_sum,
        signature=signature,
    )


def _frontier_dict(node: _Node, problem: AssignmentProblem) -> dict[str, Any]:
    return {
        "fixed": [
            {
                "detection": problem.detection_ids[detection],
                "choice": list(choice),
            }
            for detection, choice in node.fixed
        ],
        "remaining_detections": [problem.detection_ids[i] for i in node.remaining],
        "n_completions": node.n_completions,
        "log_upper_bound": node.log_ub,
        "log_residual_bound": node.log_u_sum,
    }


def enumerate_branch_and_bound(
    problem: AssignmentProblem | Mapping[str, Any],
    *,
    assignment_cap: int = 64,
    tail_tolerance: float = 1e-4,
    search_node_cap: int = 4096,
    prune_mass_floor: float = 0.0,
) -> EnumerationResult:
    """Best-first enumeration for problems with non-additive joint factors."""

    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    if assignment_cap < 1:
        raise ValidationError("assignment_cap must be at least 1")
    if search_node_cap < 1:
        raise ValidationError("search_node_cap must be at least 1")
    if not (0.0 < tail_tolerance <= 0.5):
        raise ValidationError("tail_tolerance must be in (0, 0.5]")
    if prune_mass_floor < 0.0 or not math.isfinite(prune_mass_floor):
        raise ValidationError("prune_mass_floor must be finite and non-negative")

    n_possible = count_possible(p)
    if n_possible == 0:
        return build_result(
            method="branch_and_bound",
            status="COMPLETE",
            complete=True,
            exhaustive=True,
            stop_reason=None,
            assignments=(),
            n_max=p.n_max,
            n_assignments_possible=0,
            assignment_cap=assignment_cap,
            assignments_evaluated=0,
            search_nodes_expanded=0,
            tail_bound=0.0,
            residual_mass_bound=0.0,
            log_residual_mass_bound=-math.inf,
            notes=("no structurally allowed assignment",),
            problem=p,
        )

    root = _make_node(p, (), tuple(range(p.n_detections)), 0)
    if root is None:
        return build_result(
            method="branch_and_bound",
            status="INCOMPLETE",
            complete=False,
            exhaustive=False,
            stop_reason="NO_ADMISSIBLE_BOUND",
            assignments=(),
            n_max=p.n_max,
            n_assignments_possible=n_possible,
            assignment_cap=assignment_cap,
            assignments_evaluated=0,
            search_nodes_expanded=0,
            tail_bound=None,
            notes=("a joint factor has no finite mass upper bound",),
            problem=p,
        )

    force_full = assignment_cap >= n_possible
    counter = 0
    heap: list[tuple[float, tuple[Any, ...], int, _Node]] = []

    def push(node: _Node) -> None:
        nonlocal counter
        counter += 1
        priority = math.inf if node.log_ub == -math.inf else -node.log_ub
        heapq.heappush(heap, (priority, node.signature, counter, node))

    push(root)
    retained: list[Assignment] = []
    evaluated = 0
    expanded = 0
    closed_nodes = 0
    closed_logs: list[float] = []
    discarded_logs: list[float] = []
    stop_reason: str | None = None
    budget_exhausted = False
    bound_violation = False
    floor_log = math.log(prune_mass_floor) if prune_mass_floor > 0.0 else -math.inf

    def cap_is_settled() -> bool:
        if len(retained) < assignment_cap or not heap:
            return False
        kth = retained[-1].log_weight
        max_frontier = max(node.log_ub for *_prefix, node in heap)
        # Equal-mass frontier nodes are not settled: they may contain the
        # canonical earlier member of the tie group.  Expand through equality
        # before declaring the top-K set closed.
        return max_frontier < kth - _TOL

    while heap:
        if cap_is_settled():
            stop_reason = "ASSIGNMENT_TAIL"
            break
        _, _, _, node = heapq.heappop(heap)
        if node.is_leaf:
            evaluated += 1
            assignment = node.assignment
            assert assignment is not None
            # Never certify a bound that a leaf has already contradicted.
            if node.bound_violation:
                bound_violation = True
                retained.append(assignment)
                break
            retained.append(assignment)
            retained.sort(key=lambda item: (-item.log_weight, item.signature))
            if len(retained) > assignment_cap:
                discarded = retained.pop()
                discarded_logs.append(discarded.log_weight)
            continue

        if expanded >= search_node_cap:
            # This node is still frontier.  Put it back so the reported frontier
            # remains the exact unexplored partition.
            heapq.heappush(heap, (math.inf if node.log_ub == -math.inf else -node.log_ub, node.signature, counter, node))
            budget_exhausted = True
            break

        expanded += 1
        detection = node.remaining[0]
        rest = node.remaining[1:]
        used_entities = _used_entities_from_mask(p, node.used_mask)
        choices = p.structural_choices(detection, used_entities)
        for choice in choices:
            child_fixed = tuple(sorted((*node.fixed, (detection, choice)), key=lambda item: item[0]))
            child_mask = node.used_mask
            if choice[0] == "E" and choice[1] is not None:
                child_mask |= 1 << _bit_positions(p)[int(choice[1])]
            child = _make_node(p, child_fixed, rest, child_mask)
            if child is None:
                bound_violation = True
                break
            if child.log_u_sum == -math.inf and not force_full:
                # The canonical top-K is structural: zero-mass assignments
                # count toward K.  Before K is filled, keep expanding zero
                # branches.  Once K is filled by strictly positive mass, a
                # zero branch cannot enter the top-K and may be closed.  If
                # the K-th retained mass is still -inf, keep expanding so the
                # canonical lexicographic tie order is respected.
                if len(retained) >= assignment_cap and (
                    retained[-1].log_weight != -math.inf
                ):
                    closed_nodes += 1
                    closed_logs.append(-math.inf)
                    continue
            if prune_mass_floor > 0.0 and child.log_u_sum <= floor_log:
                # A top-K result may only discard a node once its whole
                # completion space is provably no better than the current
                # K-th retained assignment.  Before the cap is filled, keep
                # expanding; otherwise pruning could return fewer than K
                # assignments or omit a better one.
                if len(retained) >= assignment_cap and (
                    child.log_u_sum < retained[-1].log_weight - _TOL
                ):
                    closed_nodes += 1
                    closed_logs.append(child.log_u_sum)
                    continue
            push(child)
        if bound_violation:
            break

    exhaustive = (
        not heap
        and closed_nodes == 0
        and not discarded_logs
        and not budget_exhausted
        and not bound_violation
    )
    if budget_exhausted:
        return build_result(
            method="branch_and_bound",
            status="INCOMPLETE",
            complete=False,
            exhaustive=False,
            stop_reason="BUDGET",
            assignments=tuple(retained),
            n_max=p.n_max,
            n_assignments_possible=n_possible,
            assignment_cap=assignment_cap,
            assignments_evaluated=evaluated,
            search_nodes_expanded=expanded,
            tail_bound=None,
            residual_mass_bound=None,
            log_residual_mass_bound=None,
            frontier_nodes=[_frontier_dict(node, p) for *_prefix, node in heap],
            closed_nodes=closed_nodes,
            notes=("search_node_cap exhausted; no tail certificate is reported",),
            problem=p,
        )
    if bound_violation:
        return build_result(
            method="branch_and_bound",
            status="INCOMPLETE",
            complete=False,
            exhaustive=False,
            stop_reason="NO_ADMISSIBLE_BOUND",
            assignments=tuple(retained),
            n_max=p.n_max,
            n_assignments_possible=n_possible,
            assignment_cap=assignment_cap,
            assignments_evaluated=evaluated,
            search_nodes_expanded=expanded,
            tail_bound=None,
            residual_mass_bound=None,
            log_residual_mass_bound=None,
            frontier_nodes=[_frontier_dict(node, p) for *_prefix, node in heap],
            closed_nodes=closed_nodes,
            notes=("a leaf or child contradicted the declared joint-factor upper bound",),
            problem=p,
        )

    frontier_logs = [node.log_u_sum for *_prefix, node in heap]
    log_frontier = logsumexp(frontier_logs)
    log_closed = logsumexp(closed_logs)
    log_discarded = logsumexp(discarded_logs)
    log_r = logsumexp((log_frontier, log_closed, log_discarded))
    retained_logs = [assignment.log_weight for assignment in retained]
    log_z = logsumexp(retained_logs)

    if exhaustive:
        tail_bound = 0.0
        log_r = -math.inf
        residual = 0.0
        complete = True
        status = "COMPLETE"
        stop_reason = None
    elif log_r == -math.inf:
        tail_bound = 0.0
        residual = 0.0
        complete = True
        status = "COMPLETE"
        stop_reason = None
    else:
        log_total = logaddexp(log_z, log_r)
        tail_bound = 1.0 if log_total == -math.inf else math.exp(log_r - log_total)
        residual = math.inf if log_r > 709.782712893384 else math.exp(log_r)
        complete = tail_bound <= tail_tolerance
        status = "COMPLETE" if complete else "INCOMPLETE"
        stop_reason = None if complete else "ASSIGNMENT_TAIL"

    return build_result(
        method="branch_and_bound",
        status=status,
        complete=complete,
        exhaustive=exhaustive,
        stop_reason=stop_reason,
        assignments=tuple(retained),
        n_max=p.n_max,
        n_assignments_possible=n_possible,
        assignment_cap=assignment_cap,
        assignments_evaluated=evaluated,
        search_nodes_expanded=expanded,
        tail_bound=tail_bound,
        residual_mass_bound=residual,
        log_residual_mass_bound=log_r,
        frontier_nodes=[_frontier_dict(node, p) for *_prefix, node in heap],
        closed_nodes=closed_nodes,
        notes=(
            "disjoint frontier",
            "residual mass includes frontier, closed nodes, and discarded leaves",
        ),
        problem=p,
    )


__all__ = ["enumerate_branch_and_bound"]
