"""Compare production fixed-lag smoothing with an independent exact smoother."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np

from rhan_atlas.belief.filter import BeliefFilter
from rhan_atlas.belief.types import (
    DetectionMeasurement,
    EpochObservation,
    FilterModel,
    InitialEntity,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.verification.smoother_reference import exact_smoother

EPS = 1e-12


def kl(p, q):
    keys = set(p) | set(q)
    pp = np.asarray([p.get(k, 0.0) for k in keys]) + EPS
    qq = np.asarray([q.get(k, 0.0) for k in keys]) + EPS
    pp /= pp.sum()
    qq /= qq.sum()
    return float(np.sum(pp * np.log(pp / qq)))


def canonical(label):
    return "birth" if str(label).startswith("b") else label


def production_smoothed_marginals(filter_instance, epoch):
    marginal = next((item for item in filter_instance.smoothed if item.epoch == epoch), None)
    if marginal is None:
        return {}, {}
    target_particles = {p.particle_id: p for p in filter_instance.history[epoch]}
    counts = defaultdict(Counter)
    weighted_states = defaultdict(list)
    weights = defaultdict(list)
    for particle_id, weight in marginal.weights_by_particle_id.items():
        particle = target_particles.get(particle_id)
        if particle is None:
            continue
        edge = next((item for item in particle.discrete_history if item.epoch == epoch), None)
        if edge is None:
            continue
        for detection_id, (kind, entity) in zip(edge.detection_ids, edge.destinations):
            if kind == "E":
                label = canonical(entity)
            elif kind == "B":
                label = "birth"
            else:
                label = "clutter"
            counts[detection_id][label] += weight
        for entity_id, state in particle.continuous.items():
            weighted_states[entity_id].append(state)
            weights[entity_id].append(weight)
    discrete = {}
    for detection_id, row in counts.items():
        total = sum(row.values())
        discrete[detection_id] = {key: value / total for key, value in row.items()}
    continuous = {}
    for entity_id, states in weighted_states.items():
        ws = np.asarray(weights[entity_id], dtype=np.float64)
        if ws.sum() <= 0.0:
            continue
        ws = ws / ws.sum()
        mean = np.sum(ws[:, None] * np.asarray([state.mean for state in states]), axis=0)
        covariance = np.zeros((8, 8))
        for state, weight in zip(states, ws):
            delta = state.mean - mean
            covariance += weight * (state.covariance + np.outer(delta, delta))
        continuous[entity_id] = (mean, covariance)
    return discrete, continuous


def run_case(seed, n, m, t):
    rng = np.random.default_rng(seed)
    init = [
        InitialEntity(f"e{i}", rng.normal(size=8), np.eye(8) * 0.5)
        for i in range(n)
    ]
    detections = [
        DetectionMeasurement(
            f"d{j}", rng.normal(size=4), float(rng.uniform(-3.0, -0.5)),
            detector_log_mark=float(rng.uniform(-1.0, 0.0)),
            birth_log_mass=float(rng.uniform(-2.0, 0.0)),
            clutter_log_mass=float(rng.uniform(-2.0, 0.0)),
        )
        for j in range(m)
    ]
    observations = [EpochObservation(0, 0, tuple(detections))]
    if t == 2:
        observations.append(EpochObservation(1, 100_000_000, tuple(detections)))
    model = FilterModel(q_pos=0.1, q_vel=0.1, survival_probability=1.0, clutter_log_density=-2.0)
    config = RuntimeConfig(
        particles_parent=512,
        particles_candidate=512,
        particles_retained=512,
        max_persistent_particles=1536,
        lag_epochs=30,
        assignment_cap=256,
        assignment_work_cap=512 * 256,
        search_node_cap=256,
        search_work_cap=512 * 256,
    )
    filt = BeliefFilter(model=model, config=config, seed=seed, initial_entities=init, initial_epoch=-1)
    for observation in observations:
        filt.step(observation)
    exact = exact_smoother(initial_entities=init, observations=observations, model=model)
    rows = []
    for epoch_index, observation in enumerate(observations):
        discrete, continuous = production_smoothed_marginals(filt, observation.epoch)
        exact_discrete = exact.detection_marginals[epoch_index]
        exact_continuous = exact.continuous_marginals[epoch_index]
        det_kl = []
        det_tv = []
        for detection in observation.detections:
            p = exact_discrete[detection.detection_id]
            q = discrete.get(detection.detection_id, {})
            det_kl.append(kl(p, q))
            det_tv.append(0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q)))
        cont = []
        missing = 0
        for entity_id, (mean, covariance) in exact_continuous.items():
            if entity_id not in continuous:
                missing += 1
                cont.append(1.0)
                continue
            fmean, fcov = continuous[entity_id]
            cont.append(
                max(
                    float(np.linalg.norm(fmean - mean)) / max(float(np.linalg.norm(mean)), 1e-6),
                    float(np.linalg.norm(fcov - covariance, ord="fro"))
                    / max(float(np.linalg.norm(covariance, ord="fro")), 1e-12),
                )
            )
        rows.append(
            {
                "epoch": observation.epoch,
                "discrete_kl": max(det_kl) if det_kl else 0.0,
                "discrete_tv": max(det_tv) if det_tv else 0.0,
                "continuous_error": max(cont) if cont else 0.0,
                "missing_entities": missing,
            }
        )
    return rows


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def main():
    rng = np.random.default_rng(20261127)
    cases = []
    for index in range(40):
        n = int(rng.integers(1, 3))
        m = int(rng.integers(1, 3))
        rows = run_case(3000 + index, n, m, 2)
        cases.extend(rows)
    report = {
        "cases": len(cases),
        "discrete_kl": summarize([row["discrete_kl"] for row in cases]),
        "discrete_tv": summarize([row["discrete_tv"] for row in cases]),
        "continuous_error": summarize([row["continuous_error"] for row in cases]),
        "missing_entities": sum(row["missing_entities"] for row in cases),
        "rows": cases,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
