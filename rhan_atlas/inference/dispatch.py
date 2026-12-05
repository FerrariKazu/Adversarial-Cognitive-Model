"""Disjoint production dispatch between Murty and branch-and-bound."""

from __future__ import annotations

from typing import Any, Mapping

from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import AssignmentProblem, parse_problem
from rhan_atlas.inference.branch_bound import enumerate_branch_and_bound
from rhan_atlas.inference.murty import enumerate_murty
from rhan_atlas.inference.result import EnumerationResult


def select_method(problem: AssignmentProblem | Mapping[str, Any]) -> str:
    """Select exactly one enumeration path.

    Additive-only problems use Murty.  Any assignment-dependent joint factor uses
    branch-and-bound.  The paths are intentionally disjoint rather than mixed.
    """

    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    if all(
        factor.additive and factor.constant_log_mass is not None
        for factor in p.joint_factors
    ):
        return "murty"
    return "branch_and_bound"


def enumerate_assignments(
    problem: AssignmentProblem | Mapping[str, Any],
    *,
    method: str = "auto",
    assignment_cap: int = 64,
    tail_tolerance: float = 1e-4,
    search_node_cap: int = 4096,
    prune_mass_floor: float = 0.0,
) -> EnumerationResult:
    """Enumerate one particle's discrete assignment space.

    ``method='auto'`` is the production dispatcher.  Explicit method requests
    are validated against the factor structure so a non-additive problem cannot
    silently enter Murty and an additive problem cannot be double-counted.
    """

    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    selected = select_method(p) if method == "auto" else method
    if selected not in {"murty", "branch_and_bound"}:
        raise ValidationError("method must be 'auto', 'murty', or 'branch_and_bound'")
    if selected == "murty" and any(not factor.additive for factor in p.joint_factors):
        raise ValidationError("non-additive joint factors cannot use the Murty path")
    if selected == "murty" and any(
        factor.constant_log_mass is None for factor in p.joint_factors
    ):
        raise ValidationError(
            "Murty additive factors must be constant; non-constant joint terms require B&B"
        )
    if selected == "murty":
        return enumerate_murty(
            p,
            assignment_cap=assignment_cap,
            tail_tolerance=tail_tolerance,
        )
    return enumerate_branch_and_bound(
        p,
        assignment_cap=assignment_cap,
        tail_tolerance=tail_tolerance,
        search_node_cap=search_node_cap,
        prune_mass_floor=prune_mass_floor,
    )


# Specification-facing alias; ``enumerate`` is intentionally not used internally.
enumerate = enumerate_assignments


def enumerate_with_config(
    problem: AssignmentProblem | Mapping[str, Any],
    config: Any | None = None,
    *,
    method: str = "auto",
) -> EnumerationResult:
    from rhan_atlas.config.runtime import RuntimeConfig

    cfg = config or RuntimeConfig()
    return enumerate_assignments(
        problem,
        method=method,
        assignment_cap=cfg.assignment_cap,
        tail_tolerance=cfg.tail_tolerance,
        search_node_cap=cfg.search_node_cap,
    )


__all__ = ["enumerate", "enumerate_assignments", "enumerate_with_config", "select_method"]
