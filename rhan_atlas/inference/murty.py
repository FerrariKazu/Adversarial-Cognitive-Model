"""Production k-best Murty enumeration for additive assignment problems.

The implementation uses the rectangular detection-choice relaxation.  It is
mathematically equivalent to the normative ``R x R`` dummy-row matrix after
projection: dummy rows only absorb unused columns and never define a hypothesis.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import (
    AssignmentProblem,
    Choice,
    CompactSolution,
    count_possible,
    evaluate_factors,
    logaddexp,
    logsumexp,
    parse_problem,
    solve_compact,
)
from rhan_atlas.inference.result import EnumerationResult, build_result


@dataclass(frozen=True)
class _Subproblem:
    forced: tuple[tuple[int, Choice], ...]
    forbidden: tuple[tuple[int, Choice], ...]


def _sum_log_values(values: Iterable[float]) -> float:
    vals = list(values)
    if any(value == -math.inf for value in vals):
        return -math.inf
    return math.fsum(vals)


def _sort_edges(edges: Iterable[tuple[int, Choice]]) -> tuple[tuple[int, Choice], ...]:
    def key(item: tuple[int, Choice]) -> tuple[int, str, int]:
        detection, choice = item
        index = int(choice[1]) if choice[0] == "E" and len(choice) > 1 and choice[1] is not None else -1
        return (detection, choice[0], index)

    return tuple(sorted(edges, key=key))


def _partition(parent: _Subproblem, solution: CompactSolution) -> tuple[_Subproblem, ...]:
    forced_map = dict(parent.forced)
    children: list[_Subproblem] = []
    for k in range(len(solution.choices)):
        if k in forced_map:
            continue
        child_forced = list(parent.forced)
        for i in range(k):
            if i not in forced_map:
                child_forced.append((i, solution.choices[i]))
        child_forbidden = list(parent.forbidden)
        child_forbidden.append((k, solution.choices[k]))
        children.append(
            _Subproblem(
                forced=_sort_edges(child_forced),
                forbidden=_sort_edges(child_forbidden),
            )
        )
    return tuple(children)


def enumerate_murty(
    problem: AssignmentProblem | Mapping[str, Any],
    *,
    assignment_cap: int = 64,
    tail_tolerance: float = 1e-4,
) -> EnumerationResult:
    """Enumerate the k-best additive assignments in non-increasing mass order."""

    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    if assignment_cap < 1:
        raise ValidationError("assignment_cap must be at least 1")
    if not (0.0 < tail_tolerance <= 0.5):
        raise ValidationError("tail_tolerance must be in (0, 0.5]")
    if any(not factor.additive for factor in p.joint_factors):
        raise ValidationError("Murty path accepts only additive factors")
    if any(factor.constant_log_mass is None for factor in p.joint_factors):
        raise ValidationError(
            "Murty path requires additive factors to be constant (no edge-dependent joint term)"
        )

    n_possible = count_possible(p)
    if n_possible == 0:
        return build_result(
            method="murty",
            status="COMPLETE",
            complete=True,
            exhaustive=True,
            stop_reason=None,
            assignments=(),
            n_max=p.n_max,
            n_assignments_possible=0,
            assignment_cap=assignment_cap,
            assignments_evaluated=0,
            tail_bound=0.0,
            residual_mass_bound=0.0,
            log_residual_mass_bound=-math.inf,
            notes=("no structurally allowed assignment",),
            problem=p,
        )

    constant_joint = _sum_log_values(
        factor.constant_log_mass if factor.constant_log_mass is not None else 0.0
        for factor in p.joint_factors
    )
    root = _Subproblem(forced=(), forbidden=())
    root_solution = solve_compact(p, dict(root.forced), root.forbidden)
    if root_solution is None:
        return build_result(
            method="murty",
            status="FAILED",
            complete=False,
            exhaustive=False,
            stop_reason="NUMERICAL",
            assignments=(),
            n_max=p.n_max,
            n_assignments_possible=n_possible,
            assignment_cap=assignment_cap,
            assignments_evaluated=0,
            tail_bound=None,
            notes=("root relaxation infeasible despite structurally allowed assignments",),
            problem=p,
        )

    counter = 0
    heap: list[tuple[float, tuple[Choice, ...], int, _Subproblem, CompactSolution]] = []

    def push(subproblem: _Subproblem, solution: CompactSolution) -> None:
        nonlocal counter
        counter += 1
        priority = math.inf if solution.log_additive == -math.inf else -solution.log_additive
        heapq.heappush(heap, (priority, solution.choices, counter, subproblem, solution))

    push(root, root_solution)
    seen: set[tuple[Choice, ...]] = set()
    retained: list[tuple[float, tuple[Choice, ...], CompactSolution]] = []
    discarded_logs: list[float] = []
    evaluated = 0
    next_log: float | None = None
    exhaustive = False

    def candidate_log(solution: CompactSolution) -> float:
        # Match ``evaluate_factors`` summation order exactly so top-K ordering
        # cannot be perturbed by a different floating-point association.
        additive = _sum_log_values(
            (p.base_log_mass, p.existence_log_mass, solution.log_additive)
        )
        return _sum_log_values((additive, constant_joint))

    def sort_key(item: tuple[float, tuple[Choice, ...], CompactSolution]):
        return (-item[0], item[1])

    while heap:
        if len(retained) >= assignment_cap:
            kth = retained[-1][0]
            top_solution = heap[0][4]
            top_log = candidate_log(top_solution)
            # Equal-mass ties at the cap boundary are not settled until every
            # assignment in that tie group has been enumerated.  This is what
            # makes the returned top-K canonical rather than solver-order
            # dependent.
            if top_log < kth and not math.isclose(top_log, kth, rel_tol=1e-12, abs_tol=1e-12):
                next_log = top_log
                break

        _, signature, _, subproblem, solution = heapq.heappop(heap)
        if signature in seen:
            # The standard prefix partition is disjoint.  A repeated projection
            # means the partition/solver contract has been violated; suppressing
            # it would silently drop that subproblem's remaining completions.
            raise ValidationError(
                "Murty produced a duplicate detection projection across disjoint subproblems"
            )
        seen.add(signature)
        evaluated += 1
        log_weight = candidate_log(solution)
        retained.append((log_weight, signature, solution))
        retained.sort(key=sort_key)
        if len(retained) > assignment_cap:
            discarded = retained.pop()
            discarded_logs.append(discarded[0])

        for child in _partition(subproblem, solution):
            child_solution = solve_compact(p, dict(child.forced), child.forbidden)
            if child_solution is not None:
                push(child, child_solution)
    else:
        exhaustive = len(retained) == n_possible

    retained_count = len(retained)
    if retained_count == n_possible:
        exhaustive = True

    assignments = tuple(
        evaluate_factors(p, solution.choices)
        for _log_weight, _signature, solution in retained
    )
    log_z = logsumexp(assignment.log_weight for assignment in assignments)

    if exhaustive:
        tail_bound = 0.0
        log_r = -math.inf
        residual = 0.0
        complete = True
        status = "COMPLETE"
        stop_reason = None
    else:
        remaining = max(0, n_possible - evaluated)
        log_queue: float
        if remaining > 0 and next_log is not None:
            log_queue = (
                -math.inf
                if next_log == -math.inf
                else math.log(remaining) + next_log
            )
        elif remaining > 0 and not heap:
            # All subproblems were exhausted but the exact structural count says
            # completions remain.  No bound may be fabricated.
            log_queue = math.nan
        else:
            log_queue = -math.inf

        if math.isnan(log_queue):
            tail_bound = None
            residual = None
            log_r = None
            complete = False
            status = "INCOMPLETE"
            stop_reason = "ASSIGNMENT_TAIL"
        else:
            log_r = logsumexp((logsumexp(discarded_logs), log_queue))
            if log_r == -math.inf:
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
        method="murty",
        status=status,
        complete=complete,
        exhaustive=exhaustive,
        stop_reason=stop_reason,
        assignments=assignments,
        n_max=p.n_max,
        n_assignments_possible=n_possible,
        assignment_cap=assignment_cap,
        assignments_evaluated=evaluated,
        tail_bound=tail_bound,
        residual_mass_bound=residual,
        log_residual_mass_bound=log_r,
        frontier_nodes=(),
        notes=(
            "rectangular_private_slot_relaxation",
            "dummy_rows_projected",
            "tie-aware top-k settling",
        ),
        problem=p,
    )


__all__ = ["enumerate_murty"]
