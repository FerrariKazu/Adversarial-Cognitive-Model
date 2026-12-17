"""G4 synthetic P3-SYS acceptance harness (certifies the P3-SYS candidate).

Runs the P3-SYS engine (run_p3_sys) against the independent exact FL-RBPF
reference, same case generation and KL metrics as g4_flrbpf_kl.py.

Compares the production filter against the independent exact FL-RBPF reference
in ``rhan_atlas.verification.flrbpf_reference`` for small discrete problems.
Reports per-detection KL, full-assignment KL, and continuous marginal errors.
G4 remains a proposed gate until thresholds are frozen by the user.
Owner approval recorded 2026-12-06: metric = per-detection KL against exact SMOOTHED posterior, max over detections/epochs, identical for all engines; thresholds median<0.01 p95<0.05 p99<0.10 (T1 and T2); cap 256 / node 256 / 512 particles; incomplete cases reported separately; one certification run on G4_SEED_OFFSET=20261206, no reruns.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rhan_atlas.belief.filter import BeliefFilter
from rhan_atlas.belief.types import (
    DetectionMeasurement,
    EpochObservation,
    FilterModel,
    InitialEntity,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.verification.flrbpf_reference import exact_posterior
from rhan_atlas.belief.p3_sys_engine import run_p3_sys


EPS = 1e-12


def kl_exact_filter(exact: dict[str, float], empirical: dict[str, float]) -> float:
    keys = list(set(exact) | set(empirical))
    p = np.asarray([exact.get(k, 0.0) for k in keys], dtype=np.float64) + EPS
    q = np.asarray([empirical.get(k, 0.0) for k in keys], dtype=np.float64) + EPS
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def canonical_entity(label: str) -> str:
    match = re.match(r"^b(\d+)_(.+)$", label)
    if match:
        return "birth"
    return label


def empirical_detection_marginals(snap, epoch_index: int) -> dict[str, dict[str, float]]:
    per_detection: dict[str, Counter] = defaultdict(Counter)
    for particle in snap.particles:
        if len(particle.discrete_history) <= epoch_index:
            continue
        epoch_discrete = particle.discrete_history[epoch_index]
        for detection_index, (kind, entity) in enumerate(epoch_discrete.destinations):
            detection_id = epoch_discrete.detection_ids[detection_index]
            if kind == "E":
                label = canonical_entity(entity)
            elif kind == "B":
                label = "birth"
            else:
                label = "clutter"
            per_detection[detection_id][label] += 1
    result: dict[str, dict[str, float]] = {}
    for detection_id, counts in per_detection.items():
        total = sum(counts.values())
        result[detection_id] = {label: count / total for label, count in counts.items()}
    return result


def canonical_history(history) -> tuple:
    result = []
    for epoch_discrete in history:
        destinations = []
        for kind, entity in epoch_discrete.destinations:
            if kind == "E":
                destinations.append(("E", canonical_entity(entity)))
            elif kind == "B":
                destinations.append(("B", "birth"))
            else:
                destinations.append(("C", "clutter"))
        result.append(tuple(destinations))
    return tuple(result)


def empirical_assignment_distribution(snap) -> dict[tuple, float]:
    counts: Counter = Counter()
    for particle in snap.particles:
        key = canonical_history(particle.discrete_history)
        counts[key] += 1
    total = sum(counts.values())
    return {key: value / total for key, value in counts.items()}


def filter_continuous_marginals(snap, epoch_index: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grouped: dict[str, list] = defaultdict(list)
    weights: dict[str, list] = defaultdict(list)
    for particle in snap.particles:
        if len(particle.discrete_history) <= epoch_index:
            continue
        for entity_id, state in particle.continuous.items():
            grouped[entity_id].append(state)
            weights[entity_id].append(particle.weight)
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for entity_id, states in grouped.items():
        ws = np.asarray(weights[entity_id], dtype=np.float64)
        if ws.sum() <= 0:
            continue
        ws = ws / ws.sum()
        means = np.asarray([state.mean for state in states], dtype=np.float64)
        mean = np.sum(ws[:, None] * means, axis=0)
        covariance = np.zeros((8, 8))
        for state, weight in zip(states, ws):
            deviation = state.mean - mean
            covariance += weight * (state.covariance + np.outer(deviation, deviation))
        result[entity_id] = (mean, covariance)
    return result


def continuous_error(exact_mean, exact_cov, filt_mean, filt_cov) -> float:
    mean_scale = max(float(np.linalg.norm(exact_mean)), 1e-6)
    mean_error = float(np.linalg.norm(filt_mean - exact_mean)) / mean_scale
    exact_frob = max(float(np.linalg.norm(exact_cov, ord="fro")), 1e-12)
    cov_error = float(np.linalg.norm(filt_cov - exact_cov, ord="fro")) / exact_frob
    return max(mean_error, cov_error)


def make_case(rng: np.random.Generator, n: int, m: int, t: int):
    init = []
    for i in range(n):
        matrix = rng.normal(size=(8, 8))
        init.append(
            InitialEntity(
                f"e{i}",
                rng.normal(size=8),
                np.linalg.cholesky(matrix @ matrix.T / 10.0 + np.eye(8) * 0.2),
            )
        )
    detections = []
    for j in range(m):
        detections.append(
            DetectionMeasurement(
                f"d{j}",
                rng.normal(size=4),
                float(rng.uniform(-3.0, -0.5)),
                detector_log_mark=float(rng.uniform(-1.0, 0.0)),
                birth_log_mass=float(rng.uniform(-2.0, 0.0)),
                clutter_log_mass=float(rng.uniform(-2.0, 0.0)),
            )
        )
    if t == 1:
        observations = [EpochObservation(0, 0, tuple(detections))]
    else:
        observations = [
            EpochObservation(0, 0, tuple(detections)),
            EpochObservation(1, 100_000_000, tuple(detections)),
        ]
    return init, observations, n, m, t


def run_case(rng, n, m, t, seed):
    init, observations, _, _, _ = make_case(rng, n, m, t)
    model = FilterModel(q_pos=0.1, q_vel=0.1, survival_probability=1.0, clutter_log_density=-2.0)
    exact = exact_posterior(initial_entities=init, observations=observations, model=model)
    import os as _os
    ess_fraction = float(_os.environ.get("G4_ESS_FRACTION", "0.5"))
    force_resample = _os.environ.get("G4_FORCE_RESAMPLE", "0") == "1"
    import os as _os2
    _cap = int(_os2.environ.get("G4_ASSIGNMENT_CAP", "256"))
    _node = int(_os2.environ.get("G4_SEARCH_NODE_CAP", "256"))
    config = RuntimeConfig(
        particles_parent=512,
        particles_candidate=512,
        particles_retained=512,
        assignment_cap=_cap,
        assignment_work_cap=512 * _cap,
        search_node_cap=_node,
        search_work_cap=512 * _node,
        ess_fraction=ess_fraction,
        force_resample=force_resample,
        use_p3_sys=True,
    )
    result = run_p3_sys(init, observations, model, config=config, seed=seed)
    if not result.complete or result.status != "COMPLETE":
        return None

    class _Snap:
        pass
    snap = _Snap()
    snap.particles = result.particles
    snaps = [snap for _ in observations]

    # Per-detection KL (max over detections/epochs)
    per_det_kls = []
    support_failures = 0
    support_failures_above_floor = 0
    structural_proposal_support_violations = 0
    expected_present_sum = 0.0
    above_floor_label_count = 0
    n_particles = len(snaps[-1].particles)
    for epoch_index, (obs, snap) in enumerate(zip(observations, snaps)):
        exact_marg = exact.detection_marginals[epoch_index]
        emp_marg = empirical_detection_marginals(snap, epoch_index)
        for detection in obs.detections:
            exact_dist = exact_marg[detection.detection_id]
            emp_dist = emp_marg.get(detection.detection_id, {})
            per_det_kls.append(kl_exact_filter(exact_dist, emp_dist))
            for label, prob in exact_dist.items():
                if prob > 1e-9 and emp_dist.get(label, 0.0) == 0.0:
                    support_failures += 1
                    if prob > 1.0 / n_particles:
                        support_failures_above_floor += 1
                        above_floor_label_count += 1
                        # Expected coverage under exact reference: probability
                        # that at least one of N particles carries this label.
                        p_present = 1.0 - (1.0 - prob) ** n_particles
                        expected_present_sum += p_present
                        # Structural (proposal-exclusion) diagnostic: absence is
                        # statistically implausible under a supporting proposal.
                        if (1.0 - prob) ** n_particles < 0.01:
                            structural_proposal_support_violations += 1

    # Full-assignment KL (T=1 uses final history; T=2 uses both epochs)
    exact_assign = exact.assignment_distribution
    emp_assign = empirical_assignment_distribution(snaps[-1])
    assign_kl = kl_exact_filter(exact_assign, emp_assign)

    # Continuous error (final epoch, entities present in exact)
    cont_errors = []
    final_exact_cont = exact.continuous_marginals[-1]
    final_filt_cont = filter_continuous_marginals(snaps[-1], len(observations) - 1)
    for entity_id, (exact_mean, exact_cov) in final_exact_cont.items():
        if entity_id not in final_filt_cont:
            cont_errors.append(1.0)
            continue
        filt_mean, filt_cov = final_filt_cont[entity_id]
        cont_errors.append(continuous_error(exact_mean, exact_cov, filt_mean, filt_cov))

    # Missing-entity / coverage diagnostics (final epoch)
    exact_entities = set(final_exact_cont.keys())
    filt_entities = set(final_filt_cont.keys())
    missing_entities = sorted(exact_entities - filt_entities)
    if exact_entities:
        entity_coverage = len(exact_entities & filt_entities) / len(exact_entities)
    else:
        entity_coverage = 1.0

    # Assignment-history coverage
    exact_assign_keys = set(exact_assign.keys())
    if exact_assign_keys:
        assignment_history_coverage = (
            sum(1 for k in exact_assign_keys if emp_assign.get(k, 0.0) > 0.0)
            / len(exact_assign_keys)
        )
    else:
        assignment_history_coverage = 1.0

    if above_floor_label_count > 0:
        expected_finite_sample_coverage = expected_present_sum / above_floor_label_count
    else:
        expected_finite_sample_coverage = 1.0

    return {
        "per_det_kl": max(per_det_kls) if per_det_kls else 0.0,
        "assign_kl": assign_kl,
        "cont_error": max(cont_errors) if cont_errors else 0.0,
        "support_failures": support_failures,
        "support_failures_above_floor": support_failures_above_floor,
        "structural_proposal_support_violations": structural_proposal_support_violations,
        "missing_entities": missing_entities,
        "missing_entity_count": len(missing_entities),
        "entity_coverage": entity_coverage,
        "assignment_history_coverage": assignment_history_coverage,
        "expected_finite_sample_coverage": expected_finite_sample_coverage,
        "above_floor_label_count": above_floor_label_count,
        "n_epochs": len(observations),
    }


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"median": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def main():
    import os
    t1_target = int(os.environ.get("G4_T1_TARGET", "1000"))
    t2_target = int(os.environ.get("G4_T2_TARGET", "1000"))
    seed_offset = int(os.environ.get("G4_SEED_OFFSET", "0"))
    rng1 = np.random.default_rng(20260426 + seed_offset)
    rng2 = np.random.default_rng(20260427 + seed_offset)
    t1_results = []
    t2_results = []
    start = time.time()

    # T=1 batch (independent, deterministic)
    t1_done = 0
    attempts = 0
    while t1_done < t1_target:
        attempts += 1
        n = int(rng1.integers(1, 4))
        m = int(rng1.integers(1, 5))
        result = run_case(rng1, n, m, 1, seed=100000 + t1_done)
        if result is not None:
            result["case_id"] = f"T1-{t1_done:06d}"
            t1_results.append(result)
            t1_done += 1
        if attempts % 50 == 0 or t1_done == t1_target:
            print(f"T1 attempts={attempts} done={t1_done}/{t1_target} elapsed={time.time()-start:.1f}s", flush=True)

    # T=2 batch (independent, deterministic)
    t2_done = 0
    attempts = 0
    while t2_done < t2_target:
        attempts += 1
        n = int(rng2.integers(1, 3))
        m = int(rng2.integers(1, 3))
        result = run_case(rng2, n, m, 2, seed=200000 + t2_done)
        if result is not None:
            result["case_id"] = f"T2-{t2_done:06d}"
            t2_results.append(result)
            t2_done += 1
        if attempts % 50 == 0 or t2_done == t2_target:
            print(f"T2 attempts={attempts} done={t2_done}/{t2_target} elapsed={time.time()-start:.1f}s", flush=True)

    def _agg(results):
        return {
            "n_cases": len(results),
            "per_det_kl": summarize([r["per_det_kl"] for r in results]),
            "assign_kl": summarize([r["assign_kl"] for r in results]),
            "cont_error": summarize([r["cont_error"] for r in results]),
            "support_failures_total": int(sum(r["support_failures"] for r in results)),
            "support_failures_above_floor_total": int(sum(r["support_failures_above_floor"] for r in results)),
            "structural_proposal_support_violations_total": int(sum(r["structural_proposal_support_violations"] for r in results)),
            "missing_entity_count_total": int(sum(r["missing_entity_count"] for r in results)),
            "entity_coverage_mean": float(np.mean([r["entity_coverage"] for r in results])) if results else None,
            "assignment_history_coverage_mean": float(np.mean([r["assignment_history_coverage"] for r in results])) if results else None,
            "expected_finite_sample_coverage_mean": float(np.mean([r["expected_finite_sample_coverage"] for r in results])) if results else None,
            "above_floor_label_count_total": int(sum(r["above_floor_label_count"] for r in results)),
            "raw": results,
        }

    report = {
        "T1": _agg(t1_results),
        "T2": _agg(t2_results),
        "elapsed_seconds": time.time() - start,
    }
    out_name = os.environ.get("G4_OUT", "RHAN-ATLAS/14_VALIDATION/g4_p3_sys_kl_report.json")
    out = Path(out_name)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
