"""Isolated P3-SYS assignment engine (joint two-epoch enumeration).

This module implements the validated P3-SYS candidate in production types:
enumeration via ``enumerate_assignments``, UKF predict/update, and systematic
resampling.  It is gated by ``RuntimeConfig.use_p3_sys`` (default False) and
does not alter the reference ``BeliefFilter._apply_assignment`` path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rhan_atlas.belief.types import (
    EpochObservation,
    FilterModel,
    InitialEntity,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import parse_problem
from rhan_atlas.inference.dispatch import enumerate_assignments
from rhan_atlas.inference.particles import EpochDiscrete, Particle, validate_particle_set
from rhan_atlas.inference.resample import systematic_resample
from rhan_atlas.inference.ukf import UKFState, predict as ukf_predict, update as ukf_update


def _logsumexp(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if v != -math.inf]
    if not finite:
        return -math.inf
    m = max(finite)
    return m + math.log(math.fsum(math.exp(v - m) for v in finite))


def _build_problem(active: Sequence[str], detections, model: FilterModel):
    assoc_rows = []
    for det in detections:
        masses = list(det.association_log_masses)
        if len(masses) != len(active):
            masses = [model.default_association_log_mass] * len(active)
        assoc_rows.append(masses)
    return parse_problem(
        {
            "n_entities": len(active),
            "entity_ids": list(active),
            "n_detections": len(detections),
            "detection_ids": [d.detection_id for d in detections],
            "association_log_masses": assoc_rows,
            "birth_log_masses": [d.birth_log_mass for d in detections],
            "clutter_log_masses": [d.clutter_log_mass for d in detections],
            "existence": [True] * len(active),
            "base_log_mass": 0.0,
        }
    )


def _eval_epoch(active, continuous, existence, categorical, survival_log, died, detections, obs, model, cap, tail_tol, node_cap):
    problem = _build_problem(active, detections, model)
    result = enumerate_assignments(
        problem,
        assignment_cap=cap,
        tail_tolerance=tail_tol,
        search_node_cap=node_cap,
    )
    complete = bool(result.complete) and result.status in {"COMPLETE", "COMPLETE_WITH_TAIL", "COMPLETE_EXACT"}
    out = []
    for assignment in result.assignments:
        new_existence = dict(existence)
        new_continuous = {k: v.copy() for k, v in continuous.items()}
        new_categorical = dict(categorical)
        detector_terms = []
        geometry_terms = []
        clutter_terms = []
        births = []
        used = set()
        existence_log = float(survival_log)
        for det_index, detection in enumerate(detections):
            choice = assignment.choices[det_index]
            kind = choice[0]
            logvar = detection.geometry_logvar
            if isinstance(logvar, (int, float)) and not isinstance(logvar, bool):
                logvar_array = np.full(4, float(logvar))
            else:
                logvar_array = np.asarray(logvar, dtype=np.float64)
            if kind == "E":
                entity_id = active[int(choice[1])]
                used.add(entity_id)
                res = ukf_update(new_continuous[entity_id], detection.geometry, logvar_array)
                new_continuous[entity_id] = res.state
                detector_terms.append(float(detection.detector_log_mark))
                geometry_terms.append(float(res.log_likelihood))
                clutter_terms.append(None)
            elif kind == "B":
                entity_id = f"b{obs.epoch}_{detection.detection_id}"
                births.append(entity_id)
                parent = model.birth_state
                if detection.birth_prior_mean is not None:
                    parent = UKFState(mean=detection.birth_prior_mean, sqrt_cov=detection.birth_prior_sqrt_cov)
                res = ukf_update(parent, detection.geometry, logvar_array)
                new_continuous[entity_id] = res.state
                new_existence[entity_id] = True
                new_categorical[entity_id] = model.categorical_prior
                existence_log += model.birth_existence_log_probability
                detector_terms.append(float(detection.detector_log_mark))
                geometry_terms.append(float(res.log_likelihood))
                clutter_terms.append(None)
            elif kind == "C":
                density = detection.clutter_log_density if detection.clutter_log_density is not None else model.clutter_log_density
                detector_terms.append(float(detection.clutter_detector_log_mark))
                geometry_terms.append(None)
                clutter_terms.append(float(density))
            else:
                raise ValidationError(f"unknown assignment choice {choice!r}")
        missed = tuple(e for e in active if e not in used)
        existence_log += len(missed) * model.miss_log_probability
        measurement_log = math.fsum(detector_terms)
        measurement_log += math.fsum(float(v) for v in geometry_terms if v is not None)
        measurement_log += math.fsum(float(v) for v in clutter_terms if v is not None)
        log_joint = float(assignment.log_weight) + measurement_log + existence_log
        clutter_ids = tuple(
            detections[i].detection_id for i, c in enumerate(assignment.choices) if c[0] == "C"
        )
        out.append(
            {
                "assignment": assignment,
                "log_joint": log_joint,
                "new_continuous": new_continuous,
                "new_existence": new_existence,
                "new_categorical": new_categorical,
                "births": births,
                "missed": missed,
                "used": used,
                "clutter": clutter_ids,
                "active": tuple(active),
                "detections": tuple(detections),
            }
        )
    return out, complete, result


@dataclass
class P3SysResult:
    particles: tuple[Particle, ...]
    logZ: float | None
    complete: bool
    status: str
    n_options: int = 0


class P3SysAssignmentEngine:
    def __init__(
        self,
        model: FilterModel,
        config: RuntimeConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.config = config or RuntimeConfig()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _destinations(self, active, choices):
        dests = []
        for choice in choices:
            if choice[0] == "E":
                dests.append(("E", active[int(choice[1])]))
            elif choice[0] == "B":
                dests.append(("B", None))
            else:
                dests.append(("C", None))
        return tuple(dests)

    def run(
        self,
        initial_entities: Sequence[InitialEntity],
        observations: Sequence[EpochObservation],
    ) -> P3SysResult:
        if len(observations) not in (1, 2):
            raise ValidationError("P3-SYS requires one or two observations")
        init_states = {e.entity_id: e.state for e in initial_entities}
        init_existence = {e.entity_id: True for e in initial_entities}
        init_categorical = {e.entity_id: self.model.categorical_prior for e in initial_entities}

        cap = int(self.config.assignment_cap)
        tail_tol = float(self.config.tail_tolerance)
        node_cap = int(self.config.search_node_cap)
        n_particles = int(self.config.particles_parent)

        obs_list = list(observations)

        if len(obs_list) == 1:
            obs0 = obs_list[0]
            active0 = tuple(sorted(init_existence.keys()))
            evals, complete, _ = _eval_epoch(
                active0,
                dict(init_states),
                dict(init_existence),
                dict(init_categorical),
                0.0,
                [],
                obs0.detections,
                obs0,
                self.model,
                cap,
                tail_tol,
                node_cap,
            )
            if not complete or not evals:
                return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=0)
            logZ = _logsumexp([e["log_joint"] for e in evals])
            probs = [0.0 if e["log_joint"] == -math.inf else math.exp(e["log_joint"] - logZ) for e in evals]
            total = math.fsum(probs)
            if total <= 0.0:
                return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=len(evals))
            probs = [p / total for p in probs]
            indices = self.rng.choice(len(probs), size=n_particles, p=probs)
            particles = []
            for k, idx in enumerate(indices):
                e = evals[idx]
                dests = self._destinations(e["active"], e["assignment"].choices)
                ed = EpochDiscrete(
                    epoch=obs0.epoch,
                    assignment_id=f"a0_{idx}",
                    born=tuple(e["births"]),
                    died=(),
                    missed=tuple(e["missed"]),
                    clutter=tuple(e["clutter"]),
                    assignment_tail_bound=None,
                    assignment_sampled_uniformly=False,
                    entity_ids=e["active"],
                    detection_ids=tuple(d.detection_id for d in obs0.detections),
                    destinations=dests,
                )
                particles.append(
                    Particle(
                        particle_id=k,
                        weight=1.0 / n_particles,
                        existence=e["new_existence"],
                        discrete_history=(ed,),
                        continuous=e["new_continuous"],
                        categorical=e["new_categorical"],
                        ancestry=(k,),
                        open_groups=(),
                    )
                )
            validated = validate_particle_set(particles, expected_count=n_particles)
            return P3SysResult(particles=validated, logZ=logZ, complete=True, status="COMPLETE", n_options=len(evals))

        # Two-epoch joint path
        obs0, obs1 = obs_list[0], obs_list[1]
        active0 = tuple(sorted(init_existence.keys()))
        epoch0_evals, complete0, _ = _eval_epoch(
            active0,
            dict(init_states),
            dict(init_existence),
            dict(init_categorical),
            0.0,
            [],
            obs0.detections,
            obs0,
            self.model,
            cap,
            tail_tol,
            node_cap,
        )
        if not complete0:
            return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=0)

        dt = (obs1.timestamp_ns - obs0.timestamp_ns) / 1e9
        if dt < 0:
            return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=0)

        options = []
        all_complete = True
        for e0 in epoch0_evals:
            if e0["log_joint"] == -math.inf:
                continue
            active1 = tuple(sorted(x for x, p in e0["new_existence"].items() if p))
            predicted = {
                ent: ukf_predict(st, dt, q_pos=self.model.q_pos, q_vel=self.model.q_vel, half_life_s=self.model.half_life_s)
                for ent, st in e0["new_continuous"].items()
            }
            epoch1_evals, complete1, _ = _eval_epoch(
                active1,
                predicted,
                e0["new_existence"],
                e0["new_categorical"],
                0.0,
                [],
                obs1.detections,
                obs1,
                self.model,
                cap,
                tail_tol,
                node_cap,
            )
            if not complete1:
                all_complete = False
                continue
            for e1 in epoch1_evals:
                if e1["log_joint"] == -math.inf:
                    continue
                used1 = e1["used"]
                missed1 = e1["missed"]
                clutter1 = e1["clutter"]
                options.append(
                    {
                        "log_mass": e0["log_joint"] + e1["log_joint"],
                        "e0": e0,
                        "e1": e1,
                        "active0": active0,
                        "active1": active1,
                        "missed0": e0["missed"],
                        "missed1": missed1,
                        "clutter0": e0["clutter"],
                        "clutter1": clutter1,
                    }
                )
        if not all_complete:
            return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=len(options))
        if not options:
            return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=0)

        logZ = _logsumexp([o["log_mass"] for o in options])
        probs = [0.0 if o["log_mass"] == -math.inf else math.exp(o["log_mass"] - logZ) for o in options]
        total = math.fsum(probs)
        if total <= 0.0:
            return P3SysResult(particles=(), logZ=None, complete=False, status="INCOMPLETE", n_options=len(options))
        probs = [p / total for p in probs]

        indices = self.rng.choice(len(probs), size=n_particles, p=probs)

        particles = []
        for k, idx in enumerate(indices):
            o = options[idx]
            e0 = o["e0"]
            e1 = o["e1"]
            dests0 = self._destinations(o["active0"], e0["assignment"].choices)
            dests1 = self._destinations(o["active1"], e1["assignment"].choices)
            ed0 = EpochDiscrete(
                epoch=obs0.epoch,
                assignment_id=f"a0_{idx}",
                born=tuple(e0["births"]),
                died=(),
                missed=tuple(o["missed0"]),
                clutter=tuple(o["clutter0"]),
                assignment_tail_bound=None,
                assignment_sampled_uniformly=False,
                entity_ids=o["active0"],
                detection_ids=tuple(d.detection_id for d in obs0.detections),
                destinations=dests0,
            )
            ed1 = EpochDiscrete(
                epoch=obs1.epoch,
                assignment_id=f"a1_{idx}",
                born=tuple(e1["births"]),
                died=(),
                missed=tuple(o["missed1"]),
                clutter=tuple(o["clutter1"]),
                assignment_tail_bound=None,
                assignment_sampled_uniformly=False,
                entity_ids=o["active1"],
                detection_ids=tuple(d.detection_id for d in obs1.detections),
                destinations=dests1,
            )
            particles.append(
                Particle(
                    particle_id=k,
                    weight=1.0 / n_particles,
                    existence=e1["new_existence"],
                    discrete_history=(ed0, ed1),
                    continuous=e1["new_continuous"],
                    categorical=e1["new_categorical"],
                    ancestry=(k,),
                    open_groups=(),
                )
            )
        validated = validate_particle_set(particles, expected_count=n_particles)
        return P3SysResult(particles=validated, logZ=logZ, complete=True, status="COMPLETE", n_options=len(options))


def run_p3_sys(initial_entities, observations, model, config=None, seed=0):
    engine = P3SysAssignmentEngine(model=model, config=config, seed=seed)
    return engine.run(initial_entities, observations)


__all__ = ["P3SysAssignmentEngine", "P3SysResult", "run_p3_sys"]
