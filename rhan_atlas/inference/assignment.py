"""Canonical discrete assignment representation and additive factor evaluation.

This module implements the detection-projection semantics from
``ASSOCIATION_ENUMERATION.md`` and ``MURTY_ASSIGNMENT.md``:

* every detection receives exactly one choice;
* an active entity receives at most one detection;
* birth and clutter choices are private to their detection;
* unused active entities are missed entities;
* dummy rows in the square Murty matrix are projected away and never create
  additional hypotheses.

The production solver uses a rectangular assignment relaxation over detection
rows.  The canonical square ``R x R`` matrix is still built and checked because
it is the normative proof object referenced by the specification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rhan_atlas.errors import SchemaError, UnsupportedCapability, ValidationError

Choice = Tuple[str, Optional[int]]
BIG = 1e12
HARD_INVALID = 1e15
INVALID_THRESHOLD = BIG / 2.0
HARD_INVALID_THRESHOLD = HARD_INVALID / 2.0


# ---------------------------------------------------------------------------
# Small numeric and parsing helpers
# ---------------------------------------------------------------------------


def logaddexp(a: float, b: float) -> float:
    """Stable ``log(exp(a) + exp(b))``."""

    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a == math.inf or b == math.inf:
        return math.inf
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def logsumexp(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if value != -math.inf]
    if not vals:
        return -math.inf
    m = max(vals)
    if m == math.inf:
        return math.inf
    return m + math.log(math.fsum(math.exp(value - m) for value in vals))


def exp_or_inf(value: float) -> float:
    if value == -math.inf:
        return 0.0
    if value > 709.782712893384:
        return math.inf
    return math.exp(value)


def _sum_logs(values: Iterable[float]) -> float:
    vals = [float(value) for value in values]
    if any(value == -math.inf for value in vals):
        return -math.inf
    return math.fsum(vals)


def _as_mapping(problem: Any) -> Mapping[str, Any]:
    if isinstance(problem, Mapping):
        return problem
    if hasattr(problem, "__dict__"):
        return problem.__dict__
    raise TypeError("problem must be a mapping or an object with __dict__")


def _first_present(mapping: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _to_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be an integer, not bool")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be an integer") from exc
    if result < 0:
        raise ValidationError(f"{name} must be non-negative")
    return result


def _to_log_mass(value: Any, name: str = "log mass") -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric") from exc
    if math.isnan(result) or result == math.inf:
        raise ValidationError(f"{name} must be finite or -inf")
    return result


def _normalise_vector(value: Any, length: int, name: str, default: float = 0.0) -> List[float]:
    if value is None:
        return [default] * length
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a sequence")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValidationError(f"{name} must be a sequence") from exc
    if len(items) != length:
        raise ValidationError(f"{name} must have length {length}")
    return [_to_log_mass(item, name) for item in items]


def _normalise_scalar_or_vector(
    value: Any, length: int, name: str, default: float = 0.0
) -> List[float]:
    if value is None:
        return [default] * length
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [_to_log_mass(value, name)] * length
    return _normalise_vector(value, length, name, default)


def _normalise_bool_vector(value: Any, length: int, name: str, default: bool = True) -> List[bool]:
    if value is None:
        return [default] * length
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a sequence of booleans")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValidationError(f"{name} must be a sequence") from exc
    if len(items) != length:
        raise ValidationError(f"{name} must have length {length}")
    return [bool(item) for item in items]


def _normalise_matrix(value: Any, rows: int, cols: int, name: str) -> List[List[float]]:
    if isinstance(value, Mapping):
        raise ValidationError(f"{name} must be a matrix-like sequence")
    try:
        outer = list(value)
    except TypeError as exc:
        raise ValidationError(f"{name} must be a sequence") from exc
    if len(outer) != rows:
        raise ValidationError(f"{name} must have {rows} rows")
    result: List[List[float]] = []
    for i, row in enumerate(outer):
        try:
            inner = list(row)
        except TypeError as exc:
            raise ValidationError(f"{name} row {i} must be a sequence") from exc
        if len(inner) != cols:
            raise ValidationError(f"{name} row {i} must have {cols} columns")
        result.append([_to_log_mass(item, name) for item in inner])
    return result


def _maybe_transpose(raw: Any, rows: int, cols: int) -> Any:
    if raw is None or isinstance(raw, Mapping):
        return raw
    try:
        outer = list(raw)
    except TypeError:
        return raw
    if len(outer) == cols and cols != rows:
        try:
            inner = list(outer[0]) if outer else []
        except TypeError:
            return raw
        if len(inner) == rows:
            return [[outer[i][j] for i in range(cols)] for j in range(rows)]
    return raw


def _ids(
    problem: Mapping[str, Any],
    n: int,
    primary_keys: Sequence[str],
    fallback_prefix: str,
    nested_key: str,
) -> List[str]:
    raw = _first_present(problem, primary_keys, None)
    if raw is None:
        return [f"{fallback_prefix}{i}" for i in range(n)]
    if isinstance(raw, Mapping):
        raw = list(raw.keys()) if len(raw) == n else list(raw.values())
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValidationError(f"{fallback_prefix}_ids must be a sequence") from exc
    if len(items) != n:
        raise ValidationError(f"{fallback_prefix}_ids must have length {n}")
    result: List[str] = []
    for i, item in enumerate(items):
        if isinstance(item, Mapping):
            result.append(str(_first_present(item, (nested_key, "id", "name"), f"{fallback_prefix}{i}")))
        else:
            result.append(str(item))
    return result


# ---------------------------------------------------------------------------
# Public value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointFactor:
    """One assignment-dependent factor.

    ``evaluate`` is called exactly once per evaluated full assignment with an
    oracle-compatible context mapping.  ``max_log_mass`` or ``upper_bound`` is
    required for branch-and-bound residual certification.  A factor without a
    bound never receives a fabricated one.
    """

    factor_id: str
    evaluate: Callable[[Mapping[str, Any]], float]
    max_log_mass: float | None = None
    upper_bound: Callable[[Mapping[str, Any]], float] | None = None
    additive: bool = False
    constant_log_mass: float | None = None

    def __post_init__(self) -> None:
        if not self.factor_id:
            raise ValidationError("joint factor_id must be non-empty")
        object.__setattr__(self, "factor_id", str(self.factor_id))
        if self.max_log_mass is not None:
            object.__setattr__(self, "max_log_mass", _to_log_mass(self.max_log_mass, "max_log_mass"))
        if self.constant_log_mass is not None:
            object.__setattr__(
                self, "constant_log_mass", _to_log_mass(self.constant_log_mass, "constant_log_mass")
            )

    def bound(self, context: Mapping[str, Any]) -> float | None:
        if self.upper_bound is not None:
            value = _to_log_mass(self.upper_bound(context), f"{self.factor_id} upper bound")
            return value
        if self.max_log_mass is not None:
            return self.max_log_mass
        return None


@dataclass(frozen=True)
class Assignment:
    """One complete detection projection with evaluated factor contributions."""

    detection_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    existence: tuple[bool, ...]
    choices: tuple[Choice, ...]
    log_weight: float
    additive_log_mass: float
    joint_log_mass: float
    base_log_mass: float
    existence_log_mass: float
    edge_contributions: tuple[float, ...]
    joint_contributions: tuple[tuple[str, float], ...]
    rank: int = -1
    assignment_id: str = ""

    def __post_init__(self) -> None:
        if self.log_weight == math.inf or math.isnan(self.log_weight):
            raise ValidationError("assignment log_weight must be finite or -inf")
        if self.additive_log_mass == math.inf or math.isnan(self.additive_log_mass):
            raise ValidationError("assignment additive_log_mass must be finite or -inf")
        if self.joint_log_mass == math.inf or math.isnan(self.joint_log_mass):
            raise ValidationError("assignment joint_log_mass must be finite or -inf")

    @property
    def signature(self) -> tuple[tuple[bool, ...], tuple[Choice, ...]]:
        return (self.existence, self.choices)

    @property
    def cost(self) -> float:
        return math.inf if self.log_weight == -math.inf else -self.log_weight

    @property
    def additive_cost(self) -> float:
        return math.inf if self.additive_log_mass == -math.inf else -self.additive_log_mass

    @property
    def births(self) -> tuple[str, ...]:
        return tuple(
            self.detection_ids[i] for i, choice in enumerate(self.choices) if choice[0] == "B"
        )

    @property
    def clutter(self) -> tuple[str, ...]:
        return tuple(
            self.detection_ids[i] for i, choice in enumerate(self.choices) if choice[0] == "C"
        )

    @property
    def observed_entities(self) -> tuple[str, ...]:
        result = []
        for choice in self.choices:
            if choice[0] == "E":
                result.append(self.entity_ids[int(choice[1])])
        return tuple(result)

    @property
    def missed_entities(self) -> tuple[str, ...]:
        observed = {
            self.entity_ids[int(choice[1])]
            for choice in self.choices
            if choice[0] == "E"
        }
        return tuple(
            entity_id
            for active, entity_id in zip(self.existence, self.entity_ids)
            if active and entity_id not in observed
        )

    @property
    def detection_to_entity(self) -> Dict[str, Optional[str]]:
        result: Dict[str, Optional[str]] = {}
        for i, choice in enumerate(self.choices):
            result[self.detection_ids[i]] = (
                self.entity_ids[int(choice[1])] if choice[0] == "E" else None
            )
        return result

    def factor_contributions(self) -> Dict[str, Any]:
        return {
            "base": self.base_log_mass,
            "edges": list(self.edge_contributions),
            "joint": dict(self.joint_contributions),
            "existence": self.existence_log_mass,
            "additive": self.additive_log_mass,
            "total": self.log_weight,
        }

    def projection(self) -> Dict[str, Any]:
        return {
            "detection_to_entity": self.detection_to_entity,
            "births": list(self.births),
            "clutter": list(self.clutter),
            "missed_entities": list(self.missed_entities),
        }

    def with_rank(self, rank: int) -> "Assignment":
        return replace(self, rank=rank, assignment_id=f"a{rank}")

    def to_projection_contract(self):
        from rhan_atlas.contracts.records import AssignmentProjection

        return AssignmentProjection.from_dict(self.projection())

    def to_hypothesis(self, tail_bound: float | None = None):
        from rhan_atlas.contracts.records import AssignmentHypothesis

        return AssignmentHypothesis.from_dict(
            {
                "assignment_id": self.assignment_id or f"a{self.rank}",
                "assignment": self.projection(),
                "log_weight": self.log_weight,
                "rank": max(0, self.rank),
                "tail_bound": tail_bound,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assignment_id": self.assignment_id or f"a{self.rank}",
            "rank": self.rank,
            "existence": list(self.existence),
            "choices": [list(choice) for choice in self.choices],
            "detection_to_entity": self.detection_to_entity,
            "births": list(self.births),
            "clutter": list(self.clutter),
            "missed_entities": list(self.missed_entities),
            "assignment": self.projection(),
            "log_weight": self.log_weight,
            "cost": self.cost,
            "additive_log_mass": self.additive_log_mass,
            "additive_cost": self.additive_cost,
            "joint_log_mass": self.joint_log_mass,
            "factor_contributions": self.factor_contributions(),
        }


@dataclass(frozen=True)
class AssignmentProblem:
    """Parsed, immutable assignment problem for one active entity set."""

    n_entities: int
    n_detections: int
    entity_ids: tuple[str, ...]
    detection_ids: tuple[str, ...]
    association_log_masses: tuple[tuple[float, ...], ...]
    birth_log_masses: tuple[float, ...]
    clutter_log_masses: tuple[float, ...]
    entity_allowed: tuple[tuple[bool, ...], ...]
    birth_allowed: tuple[bool, ...]
    clutter_allowed: tuple[bool, ...]
    base_log_mass: float
    existence: tuple[bool, ...]
    existence_log_mass: float
    joint_factors: tuple[JointFactor, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def active_indices(self) -> tuple[int, ...]:
        return tuple(i for i, active in enumerate(self.existence) if active)

    @property
    def active_entity_ids(self) -> tuple[str, ...]:
        return tuple(self.entity_ids[i] for i in self.active_indices)

    @property
    def n_max(self) -> int:
        return count_formula(self.n_detections, len(self.active_indices))

    def n_possible(self) -> int:
        return count_possible(self)

    @classmethod
    def from_mapping(cls, problem: Any) -> "AssignmentProblem":
        return parse_problem(problem)

    @classmethod
    def from_dict(cls, problem: Any) -> "AssignmentProblem":
        return parse_problem(problem)

    def edge_log_mass(self, detection_index: int, choice: Choice) -> float:
        return edge_log_mass(self, detection_index, choice)

    def choice_is_structural(self, detection_index: int, choice: Choice) -> bool:
        kind = choice[0]
        index = choice[1] if len(choice) > 1 else None
        if kind == "B":
            return self.birth_allowed[detection_index]
        if kind == "C":
            return self.clutter_allowed[detection_index]
        if kind == "E":
            return (
                index is not None
                and 0 <= int(index) < self.n_entities
                and self.existence[int(index)]
                and self.entity_allowed[detection_index][int(index)]
            )
        return False

    def structural_choices(self, detection_index: int, used_entities: Iterable[int] = ()) -> tuple[Choice, ...]:
        used = set(int(index) for index in used_entities)
        result: List[Choice] = []
        if self.birth_allowed[detection_index]:
            result.append(("B",))
        if self.clutter_allowed[detection_index]:
            result.append(("C",))
        for entity_index in self.active_indices:
            if entity_index in used:
                continue
            if self.entity_allowed[detection_index][entity_index]:
                result.append(("E", entity_index))
        return tuple(result)


@dataclass(frozen=True)
class MatrixBuild:
    matrix: tuple[tuple[float, ...], ...]
    row_map: tuple[tuple[str, int], ...]
    col_map: tuple[tuple[str, int], ...]
    n_rows: int
    n_columns: int
    active_indices: tuple[int, ...]
    big: float = BIG

    def __iter__(self):
        # Specification shorthand: ``C, row_map, col_map = build_matrix(...)``.
        yield self.matrix
        yield self.row_map
        yield self.col_map

    def validate_dimensions(self) -> None:
        size = self.n_rows
        if size != self.n_columns:
            raise ValidationError(
                f"assignment matrix must be square; got {self.n_rows}x{self.n_columns}"
            )
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            raise ValidationError("assignment matrix storage does not match its dimensions")
        detections = sum(1 for kind, _ in self.row_map if kind == "D")
        dummies = sum(1 for kind, _ in self.row_map if kind == "Dummy")
        entities = sum(1 for kind, _ in self.col_map if kind == "E")
        births = sum(1 for kind, _ in self.col_map if kind == "B")
        clutter = sum(1 for kind, _ in self.col_map if kind == "C")
        if detections + dummies != size:
            raise ValidationError("row map does not cover the matrix")
        if entities + births + clutter != size:
            raise ValidationError("column map does not cover the matrix")
        if dummies != entities + births:  # N + M
            raise ValidationError("dummy row count must be N + M")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def count_formula(detections: int, active_entities: int) -> int:
    """Canonical ``N_max`` formula."""

    if detections < 0 or active_entities < 0:
        raise ValidationError("count dimensions must be non-negative")
    total = 0
    for q in range(min(detections, active_entities) + 1):
        total += (
            math.comb(detections, q)
            * math.perm(active_entities, q)
            * (2 ** (detections - q))
        )
    return total


def _existence_prior_logs(problem: Mapping[str, Any], n: int) -> List[float]:
    raw = _first_present(
        problem,
        ("existence_prior", "existence_probabilities", "existence_prior_probabilities"),
        None,
    )
    if raw is None:
        return [math.log(0.5)] * n
    if isinstance(raw, (str, bytes)):
        raise ValidationError("existence_prior must be a sequence")
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValidationError("existence_prior must be a sequence") from exc
    if len(items) != n:
        raise ValidationError(f"existence_prior must have length {n}")
    values = [_to_log_mass(item, "existence_prior") for item in items]
    if any(0.0 < value < 1.0 for value in values):
        logs = []
        for value in values:
            if not (0.0 < value < 1.0):
                raise ValidationError("existence probability must be in (0,1)")
            logs.append(math.log(value))
        return logs
    return values


def _existence_log_mass(problem: Mapping[str, Any], existence: Sequence[bool]) -> float:
    explicit = any(
        key in problem
        for key in ("existence_prior", "existence_probabilities", "existence_prior_probabilities")
    )
    if not explicit:
        return 0.0
    logs = _existence_prior_logs(problem, len(existence))
    total = 0.0
    for active, log_p in zip(existence, logs):
        if active:
            total += log_p
        else:
            p = math.exp(log_p) if log_p < 0.0 else 1.0
            if p >= 1.0:
                return -math.inf
            total += math.log1p(-p)
    return total


def _joint_factor_from_spec(spec: Any, index: int) -> JointFactor:
    factor_id = f"joint_{index}"
    if isinstance(spec, JointFactor):
        return spec
    if callable(spec):
        return JointFactor(
            factor_id=getattr(spec, "factor_id", getattr(spec, "__name__", factor_id)),
            evaluate=spec,
            max_log_mass=getattr(spec, "max_log_mass", None),
            upper_bound=getattr(spec, "upper_bound", None),
        )
    if not isinstance(spec, Mapping):
        raise UnsupportedCapability(f"joint_factor[{index}] shape")
    factor_id = str(_first_present(spec, ("factor_id", "name"), factor_id))
    max_log_mass = _first_present(spec, ("max_log_mass", "max_log_weight"), None)
    upper_bound = _first_present(spec, ("upper_bound",), None)
    additive = bool(spec.get("additive", False))
    if "evaluate" in spec:
        evaluator = spec["evaluate"]
        if not callable(evaluator):
            raise ValidationError(f"{factor_id}.evaluate must be callable")
        return JointFactor(factor_id, evaluator, max_log_mass, upper_bound, additive)
    if "values" in spec:
        values = spec["values"]
        if not isinstance(values, Mapping):
            raise ValidationError(f"{factor_id}.values must be a mapping")
        default = _first_present(spec, ("default", "default_log_mass"), None)
        default_value = None if default is None else _to_log_mass(default, f"{factor_id} default")

        def table_evaluate(context: Mapping[str, Any]) -> float:
            choices = tuple(tuple(choice) for choice in context["choices"])
            existence = tuple(bool(value) for value in context["existence"])
            key = (existence, choices)
            if key in values:
                return _to_log_mass(values[key], factor_id)
            if choices in values:
                return _to_log_mass(values[choices], factor_id)
            as_json = _canonical_key_text(existence, choices)
            if as_json in values:
                return _to_log_mass(values[as_json], factor_id)
            oracle_json = _canonical_tuple_text(existence, choices)
            if oracle_json in values:
                return _to_log_mass(values[oracle_json], factor_id)
            if str(key) in values:
                return _to_log_mass(values[str(key)], factor_id)
            if default_value is not None:
                return default_value
            raise ValidationError(f"{factor_id} has no value for assignment {key!r}")

        return JointFactor(factor_id, table_evaluate, max_log_mass, upper_bound, additive)
    value = _first_present(spec, ("value", "log_mass", "log_weight"), None)
    if value is not None:
        constant = _to_log_mass(value, f"{factor_id} value")

        def constant_evaluate(_context: Mapping[str, Any]) -> float:
            return constant

        return JointFactor(
            factor_id,
            constant_evaluate,
            max_log_mass if max_log_mass is not None else constant,
            upper_bound,
            True,
            constant_log_mass=constant,
        )
    raise UnsupportedCapability(f"joint_factor[{index}] has no evaluate/values/value")


def _same_joint_factor(
    prior_spec: Any,
    spec: Any,
    prior: JointFactor,
    current: JointFactor,
) -> bool:
    """Return true only for an identical repeated reference, never a conflict."""

    if spec is prior_spec:
        return True
    if isinstance(spec, Mapping) and isinstance(prior_spec, Mapping):
        if spec == prior_spec:
            return True
    if prior.constant_log_mass is not None and current.constant_log_mass is not None:
        return (
            prior.constant_log_mass == current.constant_log_mass
            and prior.additive == current.additive
            and prior.max_log_mass == current.max_log_mass
            and prior.upper_bound is current.upper_bound
        )
    return prior == current


def _canonical_key_text(existence: Sequence[bool], choices: Sequence[Choice]) -> str:
    import json

    return json.dumps(
        {"existence": list(existence), "choices": [list(choice) for choice in choices]},
        sort_keys=True,
    )


def _canonical_tuple_text(existence: Sequence[bool], choices: Sequence[Choice]) -> str:
    import json

    return json.dumps(
        (tuple(bool(value) for value in existence), tuple(tuple(choice) for choice in choices)),
        sort_keys=True,
        default=str,
    )


def parse_problem(problem: Any) -> AssignmentProblem:
    """Parse an oracle-compatible problem mapping into the production model."""

    p = _as_mapping(problem)

    if not any(key in p for key in ("n_entities", "N", "num_entities", "entity_count")):
        raw_entities = _first_present(p, ("entity_ids", "entities", "entity_names"), None)
        n = len(raw_entities) if raw_entities is not None else 0
    else:
        n = _to_int(_first_present(p, ("n_entities", "N", "num_entities", "entity_count"), 0), "n_entities")
    if not any(key in p for key in ("n_detections", "M", "num_detections", "detection_count")):
        raw_detections = _first_present(p, ("detection_ids", "detections", "detection_names"), None)
        m = len(raw_detections) if raw_detections is not None else 0
    else:
        m = _to_int(
            _first_present(p, ("n_detections", "M", "num_detections", "detection_count"), 0),
            "n_detections",
        )

    entity_ids = _ids(p, n, ("entity_ids", "entities", "entity_names"), "e", "entity_id")
    detection_ids = _ids(p, m, ("detection_ids", "detections", "detection_names"), "d", "detection_id")

    raw_assoc = _first_present(
        p, ("association_log_masses", "entity_log_masses", "edge_log_masses", "log_masses"), None
    )
    raw_cost = _first_present(
        p, ("association_costs", "entity_costs", "edge_costs", "cost_matrix", "costs", "cost"), None
    )
    assoc = _normalise_matrix(_maybe_transpose(raw_assoc, m, n), m, n, "association_log_masses") if raw_assoc is not None else None
    costs = _normalise_matrix(_maybe_transpose(raw_cost, m, n), m, n, "association_costs") if raw_cost is not None else None
    if assoc is None and costs is not None:
        assoc = [[-value for value in row] for row in costs]
    if assoc is None:
        raw_weights = _first_present(p, ("association_weights", "entity_weights", "edge_weights"), None)
        if raw_weights is not None:
            weights = _normalise_matrix(_maybe_transpose(raw_weights, m, n), m, n, "association_weights")
            assoc = [[math.log(value) if value > 0.0 else -math.inf for value in row] for row in weights]
    if assoc is None:
        assoc = [[0.0] * n for _ in range(m)]

    birth = _normalise_scalar_or_vector(
        _first_present(p, ("birth_log_masses", "birth_log_mass", "birth_masses"), None),
        m,
        "birth_log_masses",
        0.0,
    )
    if _first_present(p, ("birth_costs", "birth_cost"), None) is not None:
        birth = [
            -value
            for value in _normalise_scalar_or_vector(
                _first_present(p, ("birth_costs", "birth_cost"), None),
                m,
                "birth_costs",
                0.0,
            )
        ]
    if _first_present(p, ("birth_weights", "birth_weight"), None) is not None:
        weights = _normalise_scalar_or_vector(
            _first_present(p, ("birth_weights", "birth_weight"), None), m, "birth_weights", 0.0
        )
        birth = [math.log(value) if value > 0.0 else -math.inf for value in weights]

    clutter = _normalise_scalar_or_vector(
        _first_present(p, ("clutter_log_masses", "clutter_log_mass", "clutter_masses"), None),
        m,
        "clutter_log_masses",
        0.0,
    )
    if _first_present(p, ("clutter_costs", "clutter_cost"), None) is not None:
        clutter = [
            -value
            for value in _normalise_scalar_or_vector(
                _first_present(p, ("clutter_costs", "clutter_cost"), None),
                m,
                "clutter_costs",
                0.0,
            )
        ]
    if _first_present(p, ("clutter_weights", "clutter_weight"), None) is not None:
        weights = _normalise_scalar_or_vector(
            _first_present(p, ("clutter_weights", "clutter_weight"), None), m, "clutter_weights", 0.0
        )
        clutter = [math.log(value) if value > 0.0 else -math.inf for value in weights]

    detections_raw = _first_present(p, ("detections",), None)
    if detections_raw is not None:
        try:
            det_items = list(detections_raw)
        except TypeError as exc:
            raise ValidationError("detections must be a sequence") from exc
        if len(det_items) != m:
            raise ValidationError(f"detections must have length {m}")
        for i, item in enumerate(det_items):
            if not isinstance(item, Mapping):
                continue
            values = _first_present(
                item, ("entity_log_masses", "association_log_masses", "edge_log_masses"), None
            )
            if values is not None:
                assoc[i] = _normalise_vector(values, n, f"detections[{i}].entity_log_masses")
            costs_i = _first_present(item, ("entity_costs", "association_costs", "edge_costs", "costs"), None)
            if costs_i is not None:
                assoc[i] = [-value for value in _normalise_vector(costs_i, n, f"detections[{i}].entity_costs")]
            if _first_present(item, ("birth_log_mass", "birth_mass"), None) is not None:
                birth[i] = _to_log_mass(
                    _first_present(item, ("birth_log_mass", "birth_mass"), 0.0), "birth_log_mass"
                )
            if _first_present(item, ("birth_cost",), None) is not None:
                birth[i] = -_to_log_mass(_first_present(item, ("birth_cost",), 0.0), "birth_cost")
            if _first_present(item, ("clutter_log_mass", "clutter_mass"), None) is not None:
                clutter[i] = _to_log_mass(
                    _first_present(item, ("clutter_log_mass", "clutter_mass"), 0.0),
                    "clutter_log_mass",
                )
            if _first_present(item, ("clutter_cost",), None) is not None:
                clutter[i] = -_to_log_mass(_first_present(item, ("clutter_cost",), 0.0), "clutter_cost")

    raw_allowed = _first_present(p, ("entity_allowed", "association_allowed"), None)
    if raw_allowed is None:
        allowed = [[True] * n for _ in range(m)]
    else:
        try:
            outer = list(raw_allowed)
        except TypeError as exc:
            raise ValidationError("entity_allowed must be a sequence") from exc
        if len(outer) != m:
            raise ValidationError(f"entity_allowed must have {m} rows")
        allowed = []
        for i, row in enumerate(outer):
            try:
                inner = list(row)
            except TypeError as exc:
                raise ValidationError(f"entity_allowed row {i} must be a sequence") from exc
            if len(inner) != n:
                raise ValidationError(f"entity_allowed row {i} must have {n} columns")
            allowed.append([bool(value) for value in inner])

    birth_allowed = _normalise_bool_vector(
        _first_present(p, ("birth_allowed",), None), m, "birth_allowed", True
    )
    clutter_allowed = _normalise_bool_vector(
        _first_present(p, ("clutter_allowed",), None), m, "clutter_allowed", True
    )

    if bool(_first_present(p, ("enumerate_existence",), False)):
        raise UnsupportedCapability("existence_enumeration")

    if _first_present(p, ("existence", "existence_vector"), None) is not None:
        existence = tuple(
            _normalise_bool_vector(
                _first_present(p, ("existence", "existence_vector"), None), n, "existence", True
            )
        )
    else:
        existence = tuple([True] * n)

    base = _to_log_mass(
        _first_present(p, ("base_log_mass", "log_base_mass", "constant_log_mass"), 0.0),
        "base_log_mass",
    )
    existence_mass = _existence_log_mass(p, existence)

    raw_factors = _first_present(p, ("joint_factors", "factors", "joint_factor", "factor"), None)
    factors: List[JointFactor] = []
    if raw_factors is not None:
        specs = list(raw_factors) if isinstance(raw_factors, (list, tuple)) else [raw_factors]
        seen: dict[str, tuple[Any, JointFactor]] = {}
        for index, spec in enumerate(specs):
            factor = _joint_factor_from_spec(spec, index)
            prior = seen.get(factor.factor_id)
            if prior is not None:
                prior_spec, prior_factor = prior
                if _same_joint_factor(prior_spec, spec, prior_factor, factor):
                    continue
                raise ValidationError(
                    f"conflicting duplicate joint factor_id {factor.factor_id!r}; "
                    "identical repeated references may be deduplicated, but "
                    "different contributions under one id are forbidden"
                )
            seen[factor.factor_id] = (spec, factor)
            factors.append(factor)
    # Canonical factor order makes exact-once accounting independent of the
    # caller's list order and gives deterministic contribution ordering.
    factors.sort(key=lambda factor: factor.factor_id)
    unique_factors = factors

    return AssignmentProblem(
        n_entities=n,
        n_detections=m,
        entity_ids=tuple(entity_ids),
        detection_ids=tuple(detection_ids),
        association_log_masses=tuple(tuple(row) for row in assoc),
        birth_log_masses=tuple(birth),
        clutter_log_masses=tuple(clutter),
        entity_allowed=tuple(tuple(row) for row in allowed),
        birth_allowed=tuple(birth_allowed),
        clutter_allowed=tuple(clutter_allowed),
        base_log_mass=base,
        existence=existence,
        existence_log_mass=existence_mass,
        joint_factors=tuple(unique_factors),
        raw=dict(p),
    )


# ---------------------------------------------------------------------------
# Exact structural counting
# ---------------------------------------------------------------------------


def count_possible(
    problem: AssignmentProblem,
    remaining_detections: Sequence[int] | None = None,
    used_entities: Iterable[int] = (),
) -> int:
    """Exact count of structurally allowed completions."""

    if remaining_detections is None:
        remaining = tuple(range(problem.n_detections))
    else:
        remaining = tuple(int(i) for i in remaining_detections)
    used = frozenset(int(i) for i in used_entities)
    bit_for_entity = {entity: bit for bit, entity in enumerate(problem.active_indices)}

    memo: Dict[tuple[int, int], int] = {}

    def rec(position: int, used_mask: int) -> int:
        key = (position, used_mask)
        if key in memo:
            return memo[key]
        if position == len(remaining):
            return 1
        i = remaining[position]
        total = 0
        if problem.birth_allowed[i]:
            total += rec(position + 1, used_mask)
        if problem.clutter_allowed[i]:
            total += rec(position + 1, used_mask)
        for entity in problem.active_indices:
            bit = bit_for_entity[entity]
            if used_mask & (1 << bit):
                continue
            if problem.entity_allowed[i][entity]:
                total += rec(position + 1, used_mask | (1 << bit))
        memo[key] = total
        return total

    mask = 0
    for entity in used:
        if entity in bit_for_entity:
            mask |= 1 << bit_for_entity[entity]
    return rec(0, mask)


# ---------------------------------------------------------------------------
# Matrix construction and square Hungarian solver
# ---------------------------------------------------------------------------


def build_matrix(problem: AssignmentProblem | Mapping[str, Any]) -> MatrixBuild:
    """Build the canonical ``R x R`` matrix with ``R = N_active + 2M``."""

    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    active = p.active_indices
    n_active = len(active)
    m = p.n_detections
    size = n_active + 2 * m

    row_map: List[tuple[str, int]] = [("D", i) for i in range(m)]
    row_map.extend(("Dummy", index) for index in range(n_active + m))
    col_map: List[tuple[str, int]] = [("E", entity) for entity in active]
    col_map.extend(("B", i) for i in range(m))
    col_map.extend(("C", i) for i in range(m))

    matrix = [[BIG] * size for _ in range(size)]
    entity_col = {entity: index for index, entity in enumerate(active)}
    for i in range(m):
        for entity in active:
            if p.entity_allowed[i][entity] and p.association_log_masses[i][entity] != -math.inf:
                matrix[i][entity_col[entity]] = -p.association_log_masses[i][entity]
        if p.birth_allowed[i] and p.birth_log_masses[i] != -math.inf:
            matrix[i][n_active + i] = -p.birth_log_masses[i]
        if p.clutter_allowed[i] and p.clutter_log_masses[i] != -math.inf:
            matrix[i][n_active + m + i] = -p.clutter_log_masses[i]
    for row in range(m, size):
        for col in range(size):
            matrix[row][col] = 0.0

    return MatrixBuild(
        matrix=tuple(tuple(row) for row in matrix),
        row_map=tuple(row_map),
        col_map=tuple(col_map),
        n_rows=size,
        n_columns=size,
        active_indices=tuple(active),
    )


class InfeasibleAssignment(ValueError):
    """No structurally valid assignment exists for the requested subproblem."""


def solve_hungarian(matrix: Sequence[Sequence[float]]) -> tuple[tuple[int, ...], float]:
    """Solve a square minimum-cost assignment problem.

    This is the canonical square-matrix solver used to verify the normative
    matrix construction.  The k-best production path uses the equivalent
    rectangular relaxation because dummy-row permutations carry no assignment
    information and would otherwise create duplicate detection projections.
    """

    n = len(matrix)
    if n == 0:
        return (), 0.0
    if any(len(row) != n for row in matrix):
        raise ValidationError("Hungarian matrix must be square")
    # 1-indexed potentials; the loop is the standard O(n^3) Hungarian method.
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = float(matrix[i0 - 1][j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if delta == math.inf:
                raise InfeasibleAssignment("assignment relaxation has no finite augmenting path")
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    if any(column < 0 for column in assignment):
        raise InfeasibleAssignment("Hungarian relaxation did not match every row")
    cost = -v[0]
    return tuple(assignment), float(cost)


def project_permutation(build: MatrixBuild, permutation: Sequence[int]) -> tuple[Choice, ...]:
    """Project a square-matrix perfect matching onto detection choices."""

    if len(permutation) != build.n_rows:
        raise ValidationError("permutation length does not match the matrix")
    choices: List[Choice] = []
    for i in range(sum(1 for kind, _ in build.row_map if kind == "D")):
        col = int(permutation[i])
        kind, index = build.col_map[col]
        if kind == "E":
            choices.append(("E", index))
        elif kind == "B":
            choices.append(("B",))
        elif kind == "C":
            choices.append(("C",))
        else:
            raise InfeasibleAssignment("detection row was matched to an invalid column")
    return tuple(choices)


def project_matrix_solution(
    problem: AssignmentProblem | Mapping[str, Any], build: MatrixBuild | None = None
) -> tuple[Choice, ...]:
    p = problem if isinstance(problem, AssignmentProblem) else parse_problem(problem)
    build = build or build_matrix(p)
    permutation, cost = solve_hungarian(build.matrix)
    for row_index in range(p.n_detections):
        if build.matrix[row_index][permutation[row_index]] >= INVALID_THRESHOLD:
            raise InfeasibleAssignment("optimal matching contains an invalid edge")
    return project_permutation(build, permutation)


# ---------------------------------------------------------------------------
# Rectangular relaxation used by Murty
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactSolution:
    choices: tuple[Choice, ...]
    log_additive: float
    cost: float
    has_impossible: bool


def _choice_key(choice: Choice) -> Choice:
    """Internal comparison key; public birth/clutter choices carry no index."""

    kind = choice[0]
    if kind == "E":
        return ("E", int(choice[1]))
    return (kind, None)


def _public_choice(choice: Choice) -> Choice:
    """Oracle-compatible choice tuple: ``('B',)``, ``('C',)``, ``('E', j)``."""

    kind = choice[0]
    if kind == "E":
        return ("E", int(choice[1]))
    return (kind,)


def solve_compact(
    problem: AssignmentProblem,
    fixed: Mapping[int, Choice] | None = None,
    forbidden: Iterable[tuple[int, Choice]] = (),
) -> CompactSolution | None:
    """Minimum-cost completion of a partial detection assignment.

    Structurally impossible choices use ``HARD_INVALID``; structurally valid but
    zero-mass choices use ``BIG``.  This lets the solver enumerate assignments
    whose log mass is ``-inf`` without confusing them with forbidden structure.
    """

    fixed_map = {int(i): _choice_key(choice) for i, choice in (fixed or {}).items()}
    forbidden_set = {(int(i), _choice_key(choice)) for i, choice in forbidden}
    used: set[int] = set()
    fixed_cost = 0.0
    fixed_logs: List[float] = []
    for i, choice in fixed_map.items():
        if i < 0 or i >= problem.n_detections:
            return None
        if (i, choice) in forbidden_set:
            return None
        if not problem.choice_is_structural(i, choice):
            return None
        if choice[0] == "E":
            entity = int(choice[1])
            if entity in used:
                return None
            used.add(entity)
        log_mass = problem.edge_log_mass(i, choice)
        fixed_logs.append(log_mass)
        fixed_cost += -log_mass if log_mass != -math.inf else BIG

    remaining = [i for i in range(problem.n_detections) if i not in fixed_map]
    if not remaining:
        return CompactSolution(
            choices=tuple(_public_choice(fixed_map[i]) for i in range(problem.n_detections)),
            log_additive=_sum_logs(fixed_logs),
            cost=float(fixed_cost),
            has_impossible=any(value == -math.inf for value in fixed_logs),
        )

    active = problem.active_indices
    n_active = len(active)
    columns: List[Choice] = [("E", entity) for entity in active]
    columns.extend(("B", i) for i in range(problem.n_detections))
    columns.extend(("C", i) for i in range(problem.n_detections))
    entity_column = {entity: index for index, entity in enumerate(active)}
    birth_column = {i: n_active + i for i in range(problem.n_detections)}
    clutter_column = {i: n_active + problem.n_detections + i for i in range(problem.n_detections)}

    restricted = [[HARD_INVALID] * len(columns) for _ in remaining]
    for row, detection in enumerate(remaining):
        choices = problem.structural_choices(detection, used)
        if not choices:
            return None
        for choice in choices:
            if (detection, _choice_key(choice)) in forbidden_set:
                continue
            if choice[0] == "E":
                col = entity_column[int(choice[1])]
            elif choice[0] == "B":
                col = birth_column[detection]
            else:
                col = clutter_column[detection]
            log_mass = problem.edge_log_mass(detection, choice)
            restricted[row][col] = BIG if log_mass == -math.inf else -log_mass
        if all(value >= HARD_INVALID_THRESHOLD for value in restricted[row]):
            return None

    assignment, residual_cost = _solve_rectangular(restricted, len(columns))
    if assignment is None:
        return None

    choices: List[Choice] = [("B",)] * problem.n_detections
    selected_logs: List[float] = list(fixed_logs)
    selected_cost = float(fixed_cost)
    has_impossible = any(value == -math.inf for value in fixed_logs)
    for row, detection in enumerate(remaining):
        col = assignment[row]
        if col < 0:
            return None
        selected = columns[col]
        cost = restricted[row][col]
        if cost >= HARD_INVALID_THRESHOLD:
            return None
        if cost >= INVALID_THRESHOLD:
            log_mass = -math.inf
            has_impossible = True
        else:
            log_mass = -cost
        # Ensure the selected column is the detection-private slot it claims.
        if selected[0] == "B":
            if selected[1] != detection:
                return None
            choice = ("B",)
        elif selected[0] == "C":
            if selected[1] != detection:
                return None
            choice = ("C",)
        else:
            choice = ("E", int(selected[1]))
        choices[detection] = choice
        selected_logs.append(log_mass)
        selected_cost += cost

    for detection, choice in fixed_map.items():
        choices[detection] = _public_choice(choice)
    return CompactSolution(
        choices=tuple(choices),
        log_additive=_sum_logs(selected_logs),
        cost=float(selected_cost),
        has_impossible=has_impossible,
    )


def _solve_rectangular(matrix: Sequence[Sequence[float]], columns: int) -> tuple[list[int] | None, float]:
    """Hungarian for ``rows <= columns``; every row is matched exactly once."""

    rows = len(matrix)
    if rows == 0:
        return [], 0.0
    if rows > columns:
        raise ValidationError("rectangular relaxation requires rows <= columns")
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, columns + 1):
                if used[j]:
                    continue
                cur = float(matrix[i0 - 1][j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if delta == math.inf:
                return None, math.inf
            for j in range(columns + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * rows
    for j in range(1, columns + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    if any(column < 0 for column in assignment):
        return None, math.inf
    cost = -v[0]
    return assignment, float(cost)


# ---------------------------------------------------------------------------
# Factor evaluation
# ---------------------------------------------------------------------------


def assignment_context(problem: AssignmentProblem, choices: Sequence[Choice]) -> Dict[str, Any]:
    choices_tuple = tuple(_public_choice(choice) for choice in choices)
    assignment = Assignment(
        detection_ids=problem.detection_ids,
        entity_ids=problem.entity_ids,
        existence=problem.existence,
        choices=choices_tuple,
        log_weight=0.0,
        additive_log_mass=0.0,
        joint_log_mass=0.0,
        base_log_mass=problem.base_log_mass,
        existence_log_mass=problem.existence_log_mass,
        edge_contributions=tuple(problem.edge_log_mass(i, choice) for i, choice in enumerate(choices_tuple)),
        joint_contributions=(),
    )
    return {
        "existence": list(problem.existence),
        "choices": [tuple(choice) for choice in choices_tuple],
        "assignment": {
            "detection_to_entity": assignment.detection_to_entity,
            "births": list(assignment.births),
            "clutter": list(assignment.clutter),
            "missed_entities": list(assignment.missed_entities),
        },
        "n_entities": problem.n_entities,
        "n_detections": problem.n_detections,
        "entity_ids": list(problem.entity_ids),
        "detection_ids": list(problem.detection_ids),
    }


def edge_log_mass(problem: AssignmentProblem, detection_index: int, choice: Choice) -> float:
    kind = choice[0]
    index = choice[1] if len(choice) > 1 else None
    if kind == "E":
        if index is None or not (0 <= int(index) < problem.n_entities):
            return -math.inf
        if not problem.existence[int(index)] or not problem.entity_allowed[detection_index][int(index)]:
            return -math.inf
        return float(problem.association_log_masses[detection_index][int(index)])
    if kind == "B":
        if not problem.birth_allowed[detection_index]:
            return -math.inf
        return float(problem.birth_log_masses[detection_index])
    if kind == "C":
        if not problem.clutter_allowed[detection_index]:
            return -math.inf
        return float(problem.clutter_log_masses[detection_index])
    return -math.inf


def evaluate_factors(problem: AssignmentProblem, choices: Sequence[Choice]) -> Assignment:
    """Evaluate every factor exactly once for one full assignment."""

    choices_tuple = tuple(_public_choice(choice) for choice in choices)
    context = assignment_context(problem, choices_tuple)
    edges = tuple(problem.edge_log_mass(i, choice) for i, choice in enumerate(choices_tuple))
    additive = _sum_logs((problem.base_log_mass, problem.existence_log_mass, *edges))
    joint_values: List[tuple[str, float]] = []
    for factor in problem.joint_factors:
        value = _to_log_mass(factor.evaluate(context), f"{factor.factor_id} value")
        joint_values.append((factor.factor_id, value))
    joint_total = _sum_logs(value for _, value in joint_values)
    total = _sum_logs((additive, joint_total))
    return Assignment(
        detection_ids=problem.detection_ids,
        entity_ids=problem.entity_ids,
        existence=problem.existence,
        choices=choices_tuple,
        log_weight=total,
        additive_log_mass=additive,
        joint_log_mass=joint_total,
        base_log_mass=problem.base_log_mass,
        existence_log_mass=problem.existence_log_mass,
        edge_contributions=edges,
        joint_contributions=tuple(joint_values),
    )


__all__ = [
    "Assignment",
    "AssignmentProblem",
    "BIG",
    "Choice",
    "CompactSolution",
    "HARD_INVALID",
    "InfeasibleAssignment",
    "JointFactor",
    "MatrixBuild",
    "assignment_context",
    "build_matrix",
    "count_formula",
    "count_possible",
    "edge_log_mass",
    "evaluate_factors",
    "exp_or_inf",
    "logaddexp",
    "logsumexp",
    "parse_problem",
    "project_matrix_solution",
    "project_permutation",
    "solve_compact",
    "solve_hungarian",
]

