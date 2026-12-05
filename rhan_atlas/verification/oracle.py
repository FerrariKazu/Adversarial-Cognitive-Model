"""Independent exact-enumeration oracle (Wave 0.2).

This module is the reference implementation for small, bounded discrete
assignment problems.  It is intentionally separate from any production Murty,
branch-and-bound, filter, or UKF implementation: it performs exhaustive
enumeration by direct recursion and evaluates assignment mass in log space.

Mathematical scope
------------------

For ``N`` entities and ``M`` detections, every detection is assigned to
exactly one of:

* an active entity ``E_j`` (at most one detection per entity);
* its own private birth slot ``B_i``;
* its own private clutter slot ``C_i``.

The number of distinct assignments for one active entity set is

    N_max(M, N_active) = sum_{q=0}^{min(M,N_active)}
        C(M,q) * P(N_active,q) * 2^(M-q).

The oracle enumerates this space directly.  It does not apply an assignment
cap, does not truncate, and does not reuse production enumerators.

Resource limits
---------------

The oracle is a verification tool, not a production inference engine.  By
default it accepts at most ``MAX_ENTITIES=3`` entities and
``MAX_DETECTIONS=4`` detections.  Problems outside these limits raise
``OracleResourceLimitError`` (a subclass of ``ValueError``) instead of being
silently truncated.

Independence boundary
---------------------

This module imports only the Python standard library.  It does not import
``rhan_atlas`` production components (there are none yet), SciPy, NumPy, or
any optimized assignment implementation.  Shared contracts are limited to the
immutable strings in ``rhan_atlas.contracts``; even those are not required for
the mathematics.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


MAX_ENTITIES = 3
MAX_DETECTIONS = 4


class OracleResourceLimitError(ValueError):
    """Raised when a problem exceeds the oracle's configured dimensions."""


@dataclass(frozen=True)
class OracleLimits:
    max_entities: int = MAX_ENTITIES
    max_detections: int = MAX_DETECTIONS


def _as_mapping(problem: Any) -> Mapping[str, Any]:
    if isinstance(problem, Mapping):
        return problem
    if hasattr(problem, "__dict__"):
        return problem.__dict__
    raise TypeError("problem must be a mapping or object with __dict__")


def _first_present(mapping: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _to_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _to_float(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid log mass")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be numeric") from exc
    if not math.isfinite(result) and result not in (-math.inf, math.inf):
        raise ValueError("value must be finite or -inf")
    return result


def _normalize_bool_list(value: Any, length: int, name: str) -> List[bool]:
    if value is None:
        return [True] * length
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of booleans")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc
    if len(items) != length:
        raise ValueError(f"{name} must have length {length}")
    return [bool(x) for x in items]


def _normalize_matrix(value: Any, rows: int, cols: int, name: str) -> Optional[List[List[float]]]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        # Support {"i,j": value} or nested? Keep simple: require list-like.
        raise ValueError(f"{name} must be a matrix-like sequence, not a mapping")
    try:
        outer = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc
    if len(outer) != rows:
        raise ValueError(f"{name} must have {rows} rows")
    result: List[List[float]] = []
    for i, row in enumerate(outer):
        try:
            inner = list(row)
        except TypeError as exc:
            raise ValueError(f"{name} row {i} must be a sequence") from exc
        if len(inner) != cols:
            raise ValueError(f"{name} row {i} must have {cols} columns")
        result.append([_to_float(x) for x in inner])
    return result


def _normalize_vector(value: Any, length: int, name: str, default: float = 0.0) -> List[float]:
    if value is None:
        return [default] * length
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc
    if len(items) != length:
        raise ValueError(f"{name} must have length {length}")
    return [_to_float(x) for x in items]

def _normalize_scalar_or_vector(value: Any, length: int, name: str, default: float = 0.0) -> List[float]:
    """Accept either one scalar applied to all entries or a length-``length`` sequence."""
    if value is None:
        return [default] * length
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [_to_float(value)] * length
    return _normalize_vector(value, length, name, default)


def _entity_ids(problem: Mapping[str, Any], n: int) -> List[str]:
    raw = _first_present(problem, ("entity_ids", "entities", "entity_names"), None)
    if raw is None:
        return [f"e{i}" for i in range(n)]
    if isinstance(raw, Mapping):
        raw = list(raw.keys()) if len(raw) == n else list(raw.values())
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValueError("entity_ids must be a sequence") from exc
    if len(items) != n:
        raise ValueError(f"entity_ids must have length {n}")
    result = []
    for i, item in enumerate(items):
        if isinstance(item, Mapping):
            result.append(str(_first_present(item, ("entity_id", "id", "name"), f"e{i}")))
        else:
            result.append(str(item))
    return result


def _detection_ids(problem: Mapping[str, Any], m: int) -> List[str]:
    raw = _first_present(problem, ("detection_ids", "detections", "detection_names"), None)
    if raw is None:
        return [f"d{i}" for i in range(m)]
    if isinstance(raw, Mapping):
        raw = list(raw.keys()) if len(raw) == m else list(raw.values())
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValueError("detection_ids must be a sequence") from exc
    if len(items) != m:
        raise ValueError(f"detection_ids must have length {m}")
    result = []
    for i, item in enumerate(items):
        if isinstance(item, Mapping):
            result.append(str(_first_present(item, ("detection_id", "id", "name"), f"d{i}")))
        else:
            result.append(str(item))
    return result


def _existence_prior_log(problem: Mapping[str, Any], n: int) -> List[float]:
    raw = _first_present(problem, ("existence_prior", "existence_probabilities", "existence_prior_probabilities"), None)
    if raw is None:
        # Uniform existence prior: p=1/2 for each entity.  This is a constant
        # factor across vectors and therefore cancels in conditional posteriors,
        # but it keeps the joint mass finite and normalized over 2^N vectors.
        return [math.log(0.5)] * n
    try:
        items = list(raw)
    except TypeError as exc:
        raise ValueError("existence_prior must be a sequence") from exc
    if len(items) != n:
        raise ValueError(f"existence_prior must have length {n}")
    result = []
    for x in items:
        p = _to_float(x)
        if p <= 0.0 or p >= 1.0:
            # Allow log-probability inputs? If x is already a log probability
            # (negative), keep it.  Heuristic: values in (0,1) are probabilities.
            if 0.0 < p < 1.0:
                raise ValueError("existence probability must be in (0,1)")
            result.append(p)
        else:
            result.append(p)
    # If any value is in (0,1), treat all as probabilities.
    if any(0.0 < _to_float(x) < 1.0 for x in items):
        result = []
        for x in items:
            p = _to_float(x)
            if p <= 0.0 or p >= 1.0:
                raise ValueError("existence probability must be in (0,1)")
            result.append(math.log(p))
    return result


def count_formula(m: int, n_active: int) -> int:
    """Brute-force count formula N_max(M, N_active)."""
    total = 0
    qmax = min(m, n_active)
    for q in range(qmax + 1):
        total += math.comb(m, q) * math.perm(n_active, q) * (2 ** (m - q))
    return total


def _logsumexp(values: Sequence[float]) -> float:
    finite = [v for v in values if v != -math.inf]
    if not finite:
        return -math.inf
    m = max(finite)
    if m == math.inf:
        return math.inf
    s = math.fsum(math.exp(v - m) for v in finite)
    if s == 0.0:
        return -math.inf
    return m + math.log(s)


def _canonical_key(existence: Sequence[bool], choices: Sequence[Tuple[Any, ...]]) -> Tuple[Any, ...]:
    return (tuple(bool(x) for x in existence), tuple(choices))


class ExactEnumerationOracle:
    """Independent exhaustive enumerator for small assignment problems.

    Parameters
    ----------
    limits:
        Optional :class:`OracleLimits`.  Defaults to ``N<=3, M<=4``.
    """

    def __init__(
        self,
        max_entities: Union[int, OracleLimits] = MAX_ENTITIES,
        max_detections: int = MAX_DETECTIONS,
        limits: Optional[OracleLimits] = None,
    ) -> None:
        if limits is not None:
            self.limits = limits
        elif isinstance(max_entities, OracleLimits):
            self.limits = max_entities
        else:
            self.limits = OracleLimits(
                max_entities=_to_int(max_entities, "max_entities"),
                max_detections=_to_int(max_detections, "max_detections"),
            )

    def oracle(self, problem: Any) -> Dict[str, Any]:
        """Run exhaustive enumeration and return a reference result."""
        p = _as_mapping(problem)

        n_keys = ("n_entities", "N", "num_entities", "entity_count")
        m_keys = ("n_detections", "M", "num_detections", "detection_count")
        if not any(k in p for k in n_keys):
            raw_entities_for_count = _first_present(p, ("entity_ids", "entities", "entity_names"), None)
            if raw_entities_for_count is not None:
                n = len(raw_entities_for_count)
            else:
                raw_existence_for_count = _first_present(p, ("existence", "existence_vector"), None)
                n = len(raw_existence_for_count) if raw_existence_for_count is not None else 0
        else:
            n = _to_int(_first_present(p, n_keys, 0), "n_entities")
        if not any(k in p for k in m_keys):
            raw_detections_for_count = _first_present(p, ("detection_ids", "detections", "detection_names"), None)
            if raw_detections_for_count is not None:
                m = len(raw_detections_for_count)
            else:
                m = 0
        else:
            m = _to_int(_first_present(p, m_keys, 0), "n_detections")

        if n > self.limits.max_entities:
            raise OracleResourceLimitError(
                f"n_entities={n} exceeds oracle limit {self.limits.max_entities}"
            )
        if m > self.limits.max_detections:
            raise OracleResourceLimitError(
                f"n_detections={m} exceeds oracle limit {self.limits.max_detections}"
            )

        entity_ids = _entity_ids(p, n)
        detection_ids = _detection_ids(p, m)

        # Edge log masses.  Missing values default to 0.0 (mass 1), matching the
        # missed-detection baseline's zero-cost dummy rows.
        raw_assoc_masses = _first_present(p, ("association_log_masses", "entity_log_masses", "edge_log_masses", "log_masses"), None)
        raw_assoc_costs = _first_present(p, ("association_costs", "entity_costs", "edge_costs", "cost_matrix", "costs", "cost"), None)

        def _maybe_transpose(raw: Any, rows: int, cols: int) -> Any:
            """Accept either MxN or NxM user matrices; MxN is canonical."""
            if raw is None:
                return None
            try:
                outer = list(raw)
                if len(outer) == cols and cols != rows:
                    inner = list(outer[0]) if outer else []
                    if len(inner) == rows:
                        return [[outer[i][j] for i in range(cols)] for j in range(rows)]
            except (TypeError, IndexError):
                pass
            return raw

        assoc_matrix = _normalize_matrix(_maybe_transpose(raw_assoc_masses, m, n), m, n, "association_log_masses")
        assoc_costs = _normalize_matrix(_maybe_transpose(raw_assoc_costs, m, n), m, n, "association_costs")
        if assoc_matrix is None and assoc_costs is not None:
            assoc_matrix = [[-x for x in row] for row in assoc_costs]
        if assoc_matrix is None:
            raw_assoc_weights = _first_present(p, ("association_weights", "entity_weights", "edge_weights"), None)
            if raw_assoc_weights is not None:
                weights_matrix = _normalize_matrix(_maybe_transpose(raw_assoc_weights, m, n), m, n, "association_weights")
                assoc_matrix = [
                    [math.log(x) if x > 0.0 else -math.inf for x in row]
                    for row in weights_matrix
                ]
        if assoc_matrix is None:
            assoc_matrix = [[0.0] * n for _ in range(m)]

        birth_log = _normalize_scalar_or_vector(
            _first_present(p, ("birth_log_masses", "birth_log_mass", "birth_masses"), None),
            m, "birth_log_masses", 0.0,
        )
        birth_costs = _first_present(p, ("birth_costs", "birth_cost"), None)
        if birth_costs is not None:
            birth_costs_v = _normalize_scalar_or_vector(birth_costs, m, "birth_costs", 0.0)
            birth_log = [-x for x in birth_costs_v]
        birth_weights = _first_present(p, ("birth_weights", "birth_weight"), None)
        if birth_weights is not None:
            birth_weights_v = _normalize_scalar_or_vector(birth_weights, m, "birth_weights", 0.0)
            birth_log = [math.log(x) if x > 0.0 else -math.inf for x in birth_weights_v]
        clutter_log = _normalize_scalar_or_vector(
            _first_present(p, ("clutter_log_masses", "clutter_log_mass", "clutter_masses"), None),
            m, "clutter_log_masses", 0.0,
        )
        clutter_costs = _first_present(p, ("clutter_costs", "clutter_cost"), None)
        if clutter_costs is not None:
            clutter_costs_v = _normalize_scalar_or_vector(clutter_costs, m, "clutter_costs", 0.0)
            clutter_log = [-x for x in clutter_costs_v]
        clutter_weights = _first_present(p, ("clutter_weights", "clutter_weight"), None)
        if clutter_weights is not None:
            clutter_weights_v = _normalize_scalar_or_vector(clutter_weights, m, "clutter_weights", 0.0)
            clutter_log = [math.log(x) if x > 0.0 else -math.inf for x in clutter_weights_v]

        # Per-detection overrides from a "detections" list.
        detections_raw = _first_present(p, ("detections",), None)
        if detections_raw is not None:
            try:
                det_items = list(detections_raw)
            except TypeError as exc:
                raise ValueError("detections must be a sequence") from exc
            if len(det_items) != m:
                raise ValueError(f"detections must have length {m}")
            for i, item in enumerate(det_items):
                if not isinstance(item, Mapping):
                    continue
                if _first_present(item, ("entity_log_masses", "association_log_masses", "edge_log_masses"), None) is not None:
                    vals = _normalize_vector(
                        _first_present(item, ("entity_log_masses", "association_log_masses", "edge_log_masses"), None),
                        n, f"detections[{i}].entity_log_masses", 0.0,
                    )
                    assoc_matrix[i] = vals
                if _first_present(item, ("entity_costs", "association_costs", "edge_costs", "costs"), None) is not None:
                    vals = _normalize_vector(
                        _first_present(item, ("entity_costs", "association_costs", "edge_costs", "costs"), None),
                        n, f"detections[{i}].entity_costs", 0.0,
                    )
                    assoc_matrix[i] = [-x for x in vals]
                if _first_present(item, ("birth_log_mass", "birth_mass"), None) is not None:
                    birth_log[i] = _to_float(_first_present(item, ("birth_log_mass", "birth_mass"), 0.0))
                if _first_present(item, ("birth_cost",), None) is not None:
                    birth_log[i] = -_to_float(_first_present(item, ("birth_cost",), 0.0))
                if _first_present(item, ("clutter_log_mass", "clutter_mass"), None) is not None:
                    clutter_log[i] = _to_float(_first_present(item, ("clutter_log_mass", "clutter_mass"), 0.0))
                if _first_present(item, ("clutter_cost",), None) is not None:
                    clutter_log[i] = -_to_float(_first_present(item, ("clutter_cost",), 0.0))

        raw_allowed = _first_present(p, ("entity_allowed", "association_allowed"), None)
        if raw_allowed is None:
            allowed_entity = [[True] * n for _ in range(m)]
        else:
            try:
                outer = list(raw_allowed)
            except TypeError as exc:
                raise ValueError("entity_allowed must be a sequence") from exc
            if len(outer) != m:
                raise ValueError(f"entity_allowed must have {m} rows")
            allowed_entity = []
            for i, row in enumerate(outer):
                try:
                    inner = list(row)
                except TypeError as exc:
                    raise ValueError(f"entity_allowed row {i} must be a sequence") from exc
                if len(inner) != n:
                    raise ValueError(f"entity_allowed row {i} must have {n} columns")
                allowed_entity.append([bool(x) for x in inner])

        birth_allowed = _normalize_bool_list(
            _first_present(p, ("birth_allowed",), None), m, "birth_allowed"
        )
        clutter_allowed = _normalize_bool_list(
            _first_present(p, ("clutter_allowed",), None), m, "clutter_allowed"
        )

        base_log_mass = _to_float(_first_present(p, ("base_log_mass", "log_base_mass", "constant_log_mass"), 0.0))

        # Existence handling.
        fixed_existence_raw = _first_present(p, ("existence", "existence_vector"), None)
        enumerate_existence = bool(_first_present(p, ("enumerate_existence",), False))
        if fixed_existence_raw is not None and enumerate_existence:
            raise ValueError("existence and enumerate_existence cannot both be set")

        if fixed_existence_raw is not None:
            existence_vectors = [_normalize_bool_list(fixed_existence_raw, n, "existence")]
        elif enumerate_existence:
            existence_vectors = []
            for mask in range(1 << n):
                existence_vectors.append([bool(mask & (1 << j)) for j in range(n)])
        else:
            existence_vectors = [[True] * n]

        existence_prior_logs = _existence_prior_log(p, n)
        existence_prior_explicit = any(k in p for k in ("existence_prior", "existence_probabilities", "existence_prior_probabilities"))

        # Joint factor providers.
        joint_providers: List[Any] = []
        for key in ("joint_factors", "factors", "joint_factor", "factor"):
            raw = _first_present(p, (key,), None)
            if raw is None:
                continue
            if isinstance(raw, (list, tuple)):
                joint_providers.extend(list(raw))
            else:
                joint_providers.append(raw)

        def existence_log_mass(vec: Sequence[bool]) -> float:
            if not enumerate_existence and fixed_existence_raw is None and not existence_prior_explicit:
                return 0.0
            total = 0.0
            for j in range(n):
                lp_exist = existence_prior_logs[j]
                # prior logs are log p(exists).  Convert to log(1-p) when absent.
                # If the input was a log-probability, we cannot recover p exactly;
                # store both?  We approximate log(1-p) via log1p(-exp(lp)).
                if vec[j]:
                    total += lp_exist
                else:
                    # log(1 - exp(lp_exist)), guarded.
                    e = math.exp(lp_exist) if lp_exist < 0 else 1.0
                    if e >= 1.0:
                        total += -math.inf
                    else:
                        total += math.log1p(-e)
            return total

        def joint_factor_log_mass(
            vec: Sequence[bool],
            choices: Sequence[Tuple[Any, ...]],
            assignment_dict: Dict[str, Any],
        ) -> Tuple[float, Dict[str, float]]:
            total = 0.0
            contributions: Dict[str, float] = {}
            context = {
                "existence": [bool(x) for x in vec],
                "choices": [tuple(c) for c in choices],
                "assignment": assignment_dict,
                "n_entities": n,
                "n_detections": m,
                "entity_ids": entity_ids,
                "detection_ids": detection_ids,
            }
            canonical = _canonical_key(vec, choices)
            for provider in joint_providers:
                if callable(provider):
                    value = provider(context)
                    if isinstance(value, Mapping):
                        name = str(_first_present(value, ("name", "factor_id"), f"factor_{len(contributions)}"))
                        logm = _to_float(_first_present(value, ("log_mass", "log_weight", "value"), 0.0))
                    else:
                        name = getattr(provider, "__name__", f"factor_{len(contributions)}")
                        logm = _to_float(value)
                    contributions[name] = contributions.get(name, 0.0) + logm
                    total += logm
                    continue
                if isinstance(provider, Mapping):
                    # Constant value applied to all assignments.
                    if "values" in provider:
                        vals = provider["values"]
                        if isinstance(vals, Mapping):
                            # Try several key forms.
                            key_forms = [
                                canonical,
                                tuple(choices),
                                json.dumps(canonical, sort_keys=True, default=str),
                            ]
                            logm = None
                            for kf in key_forms:
                                if kf in vals:
                                    logm = _to_float(vals[kf])
                                    break
                            if logm is None:
                                # Maybe keys are stringified tuples.
                                str_key = str(canonical)
                                if str_key in vals:
                                    logm = _to_float(vals[str_key])
                            if logm is None:
                                logm = 0.0
                            name = str(_first_present(provider, ("name", "factor_id"), "factor"))
                            contributions[name] = contributions.get(name, 0.0) + logm
                            total += logm
                            continue
                    # Constant or named value.
                    if "value" in provider or "log_mass" in provider or "log_weight" in provider:
                        logm = _to_float(_first_present(provider, ("value", "log_mass", "log_weight"), 0.0))
                        name = str(_first_present(provider, ("name", "factor_id"), "factor"))
                        contributions[name] = contributions.get(name, 0.0) + logm
                        total += logm
                        continue
                    # Unknown provider shape: ignore (do not invent semantics).
                    continue
                # Unknown provider type: ignore.
            return total, contributions

        # Enumerate.
        assignments_raw: List[Dict[str, Any]] = []
        for vec in existence_vectors:
            active_indices = [j for j in range(n) if vec[j]]
            active_set = set(active_indices)

            def rec(i: int, used: set, current: List[Tuple[Any, ...]], edge_logs: List[float]) -> None:
                if i == m:
                    # Build assignment dict.
                    entity_choices: List[Optional[int]] = [None] * m
                    for idx, choice in enumerate(current):
                        if choice[0] == "E":
                            entity_choices[idx] = int(choice[1])
                    births = [detection_ids[idx] for idx, choice in enumerate(current) if choice[0] == "B"]
                    clutter = [detection_ids[idx] for idx, choice in enumerate(current) if choice[0] == "C"]
                    det_to_entity: Dict[str, Optional[str]] = {}
                    for idx, choice in enumerate(current):
                        if choice[0] == "E":
                            det_to_entity[detection_ids[idx]] = entity_ids[int(choice[1])]
                        else:
                            det_to_entity[detection_ids[idx]] = None
                    missed = [entity_ids[j] for j in active_indices if j not in used]
                    # Non-existent entities are also missed/not active; include as missed only if existence true.
                    # (Already handled by active_indices.)
                    assignment_dict = {
                        "existence": [bool(x) for x in vec],
                        "choices": [tuple(c) for c in current],
                        "entity_choices": entity_choices,
                        "detection_to_entity": det_to_entity,
                        "births": births,
                        "clutter": clutter,
                        "missed_entities": missed,
                    }
                    edge_total = float(math.fsum(edge_logs))
                    j_total, j_contrib = joint_factor_log_mass(vec, current, assignment_dict)
                    exist_mass = existence_log_mass(vec)
                    logw = base_log_mass + exist_mass + edge_total + j_total
                    contrib = {
                        "edges": [float(x) for x in edge_logs],
                        "joint": j_contrib,
                        "existence": float(exist_mass),
                        "base": float(base_log_mass),
                        "total": float(logw),
                    }
                    assignment_dict["factor_contributions"] = contrib
                    assignment_dict["log_weight"] = float(logw)
                    assignments_raw.append(assignment_dict)
                    return

                # Birth
                if birth_allowed[i]:
                    current.append(("B",))
                    edge_logs.append(float(birth_log[i]))
                    rec(i + 1, used, current, edge_logs)
                    current.pop()
                    edge_logs.pop()
                # Clutter
                if clutter_allowed[i]:
                    current.append(("C",))
                    edge_logs.append(float(clutter_log[i]))
                    rec(i + 1, used, current, edge_logs)
                    current.pop()
                    edge_logs.pop()
                # Entities
                for j in active_indices:
                    if j in used:
                        continue
                    if not allowed_entity[i][j]:
                        continue
                    current.append(("E", j))
                    edge_logs.append(float(assoc_matrix[i][j]))
                    rec(i + 1, used | {j}, current, edge_logs)
                    current.pop()
                    edge_logs.pop()

            rec(0, set(), [], [])

        # Sort by log_weight descending, then canonical key ascending.
        def sort_key(item: Dict[str, Any]) -> Tuple[float, Tuple[Any, ...]]:
            lw = item["log_weight"]
            # For descending mass: negate finite; -inf stays last.
            if lw == -math.inf:
                primary = math.inf  # after all finite weights
            else:
                primary = -lw
            choices = tuple(item["choices"])
            existence = tuple(item["existence"])
            return (primary, existence, choices)

        assignments_raw.sort(key=sort_key)

        # Assign ranks and canonical fields.
        assignments: List[Dict[str, Any]] = []
        for idx, item in enumerate(assignments_raw):
            det_to_entity = item["detection_to_entity"]
            assignment = {
                "detection_to_entity": det_to_entity,
                "births": list(item["births"]),
                "clutter": list(item["clutter"]),
                "missed_entities": list(item["missed_entities"]),
            }
            record = {
                "assignment_id": f"a{idx}",
                "index": idx,
                "existence": [bool(x) for x in item["existence"]],
                "choices": [tuple(c) for c in item["choices"]],
                "assignment": assignment,
                "detection_to_entity": det_to_entity,
                "births": list(item["births"]),
                "clutter": list(item["clutter"]),
                "missed_entities": list(item["missed_entities"]),
                "entity_choices": list(item["entity_choices"]),
                "log_weight": float(item["log_weight"]),
                "factor_contributions": item["factor_contributions"],
                "rank": idx,
            }
            assignments.append(record)

        log_weights = [a["log_weight"] for a in assignments]

        # Normalization.
        log_partition = _logsumexp(log_weights)
        if log_partition == -math.inf:
            probabilities = [0.0 for _ in log_weights]
            normalized_log_weights = [-math.inf for _ in log_weights]
        else:
            probabilities = [math.exp(lw - log_partition) if lw != -math.inf else 0.0 for lw in log_weights]
            normalized_log_weights = [ (lw - log_partition) if lw != -math.inf else -math.inf for lw in log_weights ]

        # MAP.
        if assignments and any(lw != -math.inf for lw in log_weights):
            map_index = 0  # sorted descending already
            # Ensure first finite in tie order; sort_key already tie-breaks.
            # Find first index with max log weight.
            max_lw = max(log_weights)
            map_index = next(i for i, lw in enumerate(log_weights) if lw == max_lw)
        else:
            map_index = None
        map_assignment = assignments[map_index] if (map_index is not None and assignments) else None
        map_log_weight = assignments[map_index]["log_weight"] if map_assignment is not None else None

        # Marginals.
        marginals: Dict[str, Any] = {
            "assignments": [float(x) for x in probabilities],
            "detections": {},
            "missed_entities": {},
        }
        for di, det_id in enumerate(detection_ids):
            det_marg: Dict[str, float] = {}
            # entity choices
            for ej, ent_id in enumerate(entity_ids):
                prob = 0.0
                for a, p_a in zip(assignments, probabilities):
                    if a["entity_choices"][di] == ej:
                        prob += p_a
                det_marg[ent_id] = float(prob)
            # birth
            birth_prob = 0.0
            for a, p_a in zip(assignments, probabilities):
                if det_id in a["births"]:
                    birth_prob += p_a
            det_marg["birth"] = float(birth_prob)
            # clutter
            clutter_prob = 0.0
            for a, p_a in zip(assignments, probabilities):
                if det_id in a["clutter"]:
                    clutter_prob += p_a
            det_marg["clutter"] = float(clutter_prob)
            marginals["detections"][det_id] = det_marg

        for ej, ent_id in enumerate(entity_ids):
            missed_prob = 0.0
            for a, p_a in zip(assignments, probabilities):
                if ent_id in a["missed_entities"]:
                    missed_prob += p_a
            marginals["missed_entities"][ent_id] = float(missed_prob)

        # Existence posterior.
        existence_posterior_list = []
        existence_prob_by_vector: Dict[str, float] = {}
        seen_vectors = set()
        for vec in existence_vectors:
            vec_tuple = tuple(bool(x) for x in vec)
            if vec_tuple in seen_vectors:
                continue
            seen_vectors.add(vec_tuple)
            prob = 0.0
            for a, p_a in zip(assignments, probabilities):
                if tuple(a["existence"]) == vec_tuple:
                    prob += p_a
            existence_posterior_list.append({
                "existence": [bool(x) for x in vec_tuple],
                "probability": float(prob),
            })
            existence_prob_by_vector[str(vec_tuple)] = float(prob)

        entity_existence_marginals = []
        for j in range(n):
            prob = 0.0
            for item in existence_posterior_list:
                if item["existence"][j]:
                    prob += item["probability"]
            entity_existence_marginals.append(float(prob))

        # n_max
        if enumerate_existence and fixed_existence_raw is None:
            n_max = 0
            for vec in existence_vectors:
                n_max += count_formula(m, sum(1 for x in vec if x))
        elif fixed_existence_raw is not None:
            n_max = count_formula(m, sum(1 for x in existence_vectors[0] if x))
        else:
            n_max = count_formula(m, n)

        # Hash.
        hash_payload = {
            "n_entities": n,
            "n_detections": m,
            "n_assignments": len(assignments),
            "log_partition": log_partition,
            "assignments": [
                {"existence": a["existence"], "choices": [list(c) for c in a["choices"]], "log_weight": a["log_weight"]}
                for a in assignments
            ],
        }
        digest = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

        result: Dict[str, Any] = {
            "status": "COMPLETE",
            "complete": True,
            "truncated": False,
            "resource_limited": False,
            "empty": len(assignments) == 0,
            "all_impossible": bool(assignments) and all(lw == -math.inf for lw in log_weights),
            "n_entities": n,
            "n_detections": m,
            "n_assignments": len(assignments),
            "n_max": n_max,
            "assignments": assignments,
            "log_weights": [float(x) for x in log_weights],
            "weights": [float(x) for x in probabilities],  # normalized probabilities
            "unnormalized_weights": [ (0.0 if lw == -math.inf else (math.exp(lw) if lw <= 745.0 else float("inf"))) for lw in log_weights ],
            "log_partition": float(log_partition),
            "log_Z": float(log_partition),
            "logZ": float(log_partition),
            "partition": (0.0 if log_partition == -math.inf else (math.exp(log_partition) if log_partition <= 745.0 else float("inf"))),
            "Z": (0.0 if log_partition == -math.inf else (math.exp(log_partition) if log_partition <= 745.0 else float("inf"))),
            "normalized_log_weights": [float(x) for x in normalized_log_weights],
            "normalized_weights": [float(x) for x in probabilities],
            "probabilities": [float(x) for x in probabilities],
            "assignment_probabilities": [float(x) for x in probabilities],
            "assignment_marginals": [float(x) for x in probabilities],
            "posterior_assignment": [float(x) for x in probabilities],
            "posterior_assignments": [float(x) for x in probabilities],
            "posterior_assignment_by_id": {a["assignment_id"]: float(p) for a, p in zip(assignments, probabilities)},
            "assignments_by_id": {a["assignment_id"]: a for a in assignments},
            "map_index": map_index,
            "map_assignment": map_assignment,
            "best_assignment": map_assignment,
            "map_log_weight": (float(map_log_weight) if map_log_weight is not None else None),
            "marginals": marginals,
            "detection_marginals": marginals["detections"],
            "missed_entity_marginals": marginals["missed_entities"],
            "existence_posterior": existence_posterior_list,
            "posterior_xi": [float(item["probability"]) for item in existence_posterior_list],
            "posterior_xi_vectors": existence_posterior_list,
            "posterior_xi_by_vector": existence_prob_by_vector,
            "xi_marginals": entity_existence_marginals,
            "entity_existence_marginals": entity_existence_marginals,
            "factor_contributions": [a["factor_contributions"] for a in assignments],
            "enumeration": {
                "method": "exhaustive_recursion",
                "complete": True,
                "truncated": False,
                "resource_limited": False,
                "existence_enumerated": enumerate_existence and fixed_existence_raw is None,
            },
            "continuous_posterior": None,
            "continuous_posterior_status": "UNSUPPORTED",
            "limits": {
                "max_entities": self.limits.max_entities,
                "max_detections": self.limits.max_detections,
            },
            "hash": digest,
        }
        return result


def oracle(
    problem: Any,
    max_entities: Union[int, OracleLimits] = MAX_ENTITIES,
    max_detections: int = MAX_DETECTIONS,
) -> Dict[str, Any]:
    """Module-level convenience wrapper."""
    return ExactEnumerationOracle(max_entities, max_detections).oracle(problem)


__all__ = [
    "ExactEnumerationOracle",
    "OracleLimits",
    "OracleResourceLimitError",
    "count_formula",
    "oracle",
]
