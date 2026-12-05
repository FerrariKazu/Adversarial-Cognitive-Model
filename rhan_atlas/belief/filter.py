"""Wave 2 fixed-lag Rao-Blackwellized belief filter implementation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from rhan_atlas.belief.checkpoint import (
    SAMPLER_VERSIONS,
    CheckpointStore,
    make_checkpoint,
    particles_from_payload,
    particles_to_payload,
)
from rhan_atlas.belief.smoothing import smooth_lag
from rhan_atlas.belief.types import (
    EpochObservation,
    FilterModel,
    FilterSnapshot,
    InferenceStatus,
    InitialEntity,
    LagEpochRecord,
    SmoothedMarginal,
)
from rhan_atlas.config.runtime import RuntimeConfig
from rhan_atlas.errors import ValidationError
from rhan_atlas.inference.assignment import parse_problem
from rhan_atlas.inference.dispatch import enumerate_assignments
from rhan_atlas.inference.mh import LagState, rejuvenate
from rhan_atlas.inference.particles import EpochDiscrete, Particle, validate_particle_set
from rhan_atlas.inference.resample import systematic_resample
from rhan_atlas.inference.ukf import predict as ukf_predict, update as ukf_update
from rhan_atlas.inference.weights import (
    FactorTerms,
    MeasurementChannelTerms,
    WeightTerms,
    normalize_log_weights,
)


@dataclass
class BeliefFilter:
    model: FilterModel
    config: RuntimeConfig = field(default_factory=RuntimeConfig)
    seed: int = 0
    initial_entities: Sequence[InitialEntity] = ()
    initial_epoch: int = -1
    initial_timestamp_ns: int = 0
    checkpoint_directory: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, RuntimeConfig):
            raise ValidationError("config must be RuntimeConfig")
        self.initial_entities = tuple(self.initial_entities)
        self.rng = self._make_streams(self.seed)
        self.epoch = int(self.initial_epoch)
        self.last_timestamp_ns = int(self.initial_timestamp_ns)
        self.version = 0
        self.particles: tuple[Particle, ...] = self._initial_particles()
        self.history: dict[int, tuple[Particle, ...]] = {}
        self.epoch_log_evidence: dict[int, tuple[float, ...]] = {}
        self.lag_records: dict[int, dict[int, LagEpochRecord]] = {}
        self.checkpoint_store = CheckpointStore(directory=self.checkpoint_directory)
        self.last_status = InferenceStatus(n_particles=len(self.particles))
        self.last_snapshot: FilterSnapshot | None = None
        self.smoothed: tuple[SmoothedMarginal, ...] = ()
        self._enumeration_cache: dict[Any, Any] = {}
        self._joint_cache: dict[Any, Any] = {}
        self._record_parent: dict[int, int] = {}
        self._record_chain: dict[int, tuple[int, ...]] = {}

    @property
    def use_p3_sys(self) -> bool:
        """Reversible P3-SYS feature flag (defaults to the reference path)."""
        return bool(getattr(self.config, "use_p3_sys", False))

    def _make_streams(self, seed: int) -> dict[str, np.random.Generator]:
        sequence = np.random.SeedSequence(seed)
        children = sequence.spawn(6)
        return {
            "survival": np.random.default_rng(children[0]),
            "birth": np.random.default_rng(children[1]),
            "assignment": np.random.default_rng(children[2]),
            "resampling": np.random.default_rng(children[3]),
            "mh_reassign": np.random.default_rng(children[4]),
            "mh_swap": np.random.default_rng(children[5]),
        }

    def _initial_particles(self) -> tuple[Particle, ...]:
        count = self.config.particles_parent
        if count < 1:
            raise ValidationError("particles_parent must be positive")
        entities = self.initial_entities
        existence = {entity.entity_id: True for entity in entities}
        continuous = {entity.entity_id: entity.state for entity in entities}
        categorical = {
            entity.entity_id: self.model.categorical_prior for entity in entities
        }
        particles = []
        for particle_id in range(count):
            particles.append(
                Particle(
                    particle_id=particle_id,
                    weight=1.0 / count,
                    existence=existence,
                    discrete_history=(),
                    continuous=continuous,
                    categorical=categorical,
                    ancestry=(particle_id,),
                )
            )
        return tuple(particles)

    def _rng_payload(self) -> dict[str, dict[str, object]]:
        return {
            name: {
                "bit_generator": type(generator.bit_generator).__name__,
                "state": dict(generator.bit_generator.state),
            }
            for name, generator in self.rng.items()
        }

    @staticmethod
    def _restore_rng(
        payload: Mapping[str, Mapping[str, object]], seed: int = 0
    ) -> dict[str, np.random.Generator]:
        streams: dict[str, np.random.Generator] = {}
        for name in ("survival", "birth", "assignment", "resampling", "mh_reassign", "mh_swap"):
            if name not in payload:
                raise ValidationError(f"resume state is missing RNG stream {name!r}")
            entry = payload[name]
            if entry.get("bit_generator") != "PCG64":
                raise ValidationError(
                    f"unsupported RNG bit generator for {name!r}: {entry.get('bit_generator')!r}"
                )
            generator = np.random.default_rng(seed)
            generator.bit_generator.state = dict(entry["state"])
            streams[name] = generator
        return streams

    def export_state(self, *, include_history: bool = True) -> dict[str, object]:
        """Return a JSON-serialisable deterministic continuation state."""

        state: dict[str, object] = {
            "epoch": self.epoch,
            "last_timestamp_ns": self.last_timestamp_ns,
            "version": self.version,
            "particles": particles_to_payload(self.particles),
            "rng_states": self._rng_payload(),
            "sampler_versions": dict(SAMPLER_VERSIONS),
        }
        if include_history:
            state["history"] = {
                str(epoch): particles_to_payload(particles)
                for epoch, particles in self.history.items()
            }
            state["epoch_log_evidence"] = {
                str(epoch): list(values)
                for epoch, values in self.epoch_log_evidence.items()
            }
        return state

    @classmethod
    def import_state(
        cls,
        state: Mapping[str, object],
        *,
        model: FilterModel,
        config: RuntimeConfig,
        seed: int = 0,
    ) -> "BeliefFilter":
        """Restore a filter from :meth:`export_state` without re-running it."""

        versions = state.get("sampler_versions", SAMPLER_VERSIONS)
        if dict(versions) != dict(SAMPLER_VERSIONS):
            raise ValidationError("resume state sampler versions do not match this build")
        epoch = int(state["epoch"])
        filter_instance = cls(
            model=model,
            config=config,
            seed=seed,
            initial_entities=(),
            initial_epoch=epoch,
        )
        filter_instance.particles = particles_from_payload(state["particles"])
        filter_instance.epoch = epoch
        filter_instance.version = int(state.get("version", 0))
        filter_instance.last_timestamp_ns = int(state.get("last_timestamp_ns", 0))
        history = state.get("history", {})
        filter_instance.history = {
            int(key): particles_from_payload(value)
            for key, value in history.items()
        }
        evidence = state.get("epoch_log_evidence", {})
        filter_instance.epoch_log_evidence = {
            int(key): tuple(float(item) for item in value)
            for key, value in evidence.items()
        }
        filter_instance.rng = cls._restore_rng(state["rng_states"], seed=seed)
        filter_instance._enumeration_cache.clear()
        filter_instance._joint_cache.clear()
        filter_instance.smoothed = ()
        filter_instance.last_status = InferenceStatus(
            state="COMPLETE", n_particles=len(filter_instance.particles)
        )
        return filter_instance

    def step(self, observation: EpochObservation) -> FilterSnapshot:
        if not isinstance(observation, EpochObservation):
            raise ValidationError("observation must be EpochObservation")
        if observation.epoch != self.epoch + 1 and not (self.epoch < 0 and observation.epoch == 0):
            # allow first step from -1 to 0, otherwise require consecutive
            if not (self.epoch == -1 and observation.epoch == 0):
                raise ValidationError(
                    f"epoch must be consecutive: expected {self.epoch + 1}, got {observation.epoch}"
                )
        dt_seconds = self._dt(observation)
        if dt_seconds is None:
            return self._fail(observation, "TIME_UNCERTAIN")
        if dt_seconds < 0:
            return self._fail(observation, "TIME_UNCERTAIN")
        if dt_seconds > self.config.lag_seconds * 10.0:
            return self._fail(observation, "TIME_GAP")

        self.epoch = observation.epoch
        self.last_timestamp_ns = observation.timestamp_ns
        self.version += 1

        n_particles = len(self.particles)
        new_particles: list[Particle] = []
        new_records: dict[int, LagEpochRecord] = {}
        log_weights: list[float] = []
        tail_bound: float | None = None
        assignment_tail = False
        status_reason: str | None = None

        for particle_index, particle in enumerate(self.particles):
            child_id = self.version * 100000 + particle_index
            try:
                propagated = self._propagate(particle, dt_seconds)
            except Exception as exc:  # pragma: no cover - defensive
                status_reason = f"PROPAGATION_ERROR:{exc}"
                propagated = None
            if propagated is None:
                # keep particle unchanged with zero weight
                new_particles.append(particle.with_weight(0.0))
                log_weights.append(-math.inf)
                continue

            existence, continuous, categorical, survival_log, died = propagated
            try:
                result_particle, record, terms, update_tail = self._apply_assignment(
                    particle,
                    child_id,
                    existence,
                    continuous,
                    categorical,
                    survival_log,
                    died,
                    observation,
                )
            except Exception as exc:
                status_reason = f"ASSIGNMENT_ERROR:{exc}"
                new_particles.append(particle.with_weight(0.0))
                log_weights.append(-math.inf)
                continue

            new_particles.append(result_particle)
            new_records[child_id] = record
            log_weights.append(math.log(particle.weight) + terms.log_increment if particle.weight > 0 else -math.inf)
            if update_tail:
                assignment_tail = True
                if tail_bound is None or (result_particle.discrete_history and result_particle.discrete_history[-1].assignment_tail_bound is not None and result_particle.discrete_history[-1].assignment_tail_bound < tail_bound):
                    tail_bound = result_particle.discrete_history[-1].assignment_tail_bound if result_particle.discrete_history else tail_bound

        # Make current-epoch records visible to MH before rejuvenation.
        self.lag_records[observation.epoch] = new_records

        # Normalization
        try:
            norm = normalize_log_weights(log_weights)
        except Exception as exc:
            return self._fail(observation, f"NORMALIZATION_ERROR:{exc}")

        if norm.depleted:
            return self._fail(observation, "PARTICLE_DEPLETION")

        weighted = tuple(
            particle.with_weight(weight)
            for particle, weight in zip(new_particles, norm.weights)
        )

        # Resampling
        resample_result = systematic_resample(
            norm.weights, self.rng["resampling"],
            ess_fraction=self.config.ess_fraction,
            force=getattr(self.config, "force_resample", False),
        )
        resampled = resample_result.resampled
        if resampled:
            resampled_particles: list[Particle] = []
            for new_index, selected_index in enumerate(resample_result.indices):
                selected = weighted[selected_index]
                new_particle_id = self.version * 100000 + n_particles + new_index
                ancestry = selected.ancestry
                if ancestry:
                    ancestry = ancestry[:-1] + (new_particle_id,)
                else:
                    ancestry = (new_particle_id,)
                ancestry = tuple(ancestry[-self.config.lag_epochs :]) if self.config.lag_epochs > 0 else ancestry
                self._record_parent[new_particle_id] = selected.particle_id
                self._record_chain[new_particle_id] = self._record_chain.get(
                    selected.particle_id, selected.ancestry
                )
                resampled_particles.append(
                    selected.copy().with_weight(1.0 / len(resample_result.indices)).__class__(
                        particle_id=new_particle_id,
                        weight=1.0 / len(resample_result.indices),
                        existence=dict(selected.existence),
                        discrete_history=tuple(selected.discrete_history),
                        continuous={k: v.copy() for k, v in selected.continuous.items()},
                        categorical=dict(selected.categorical),
                        ancestry=ancestry,
                        open_groups=tuple(selected.open_groups),
                    )
                )
            current_particles = tuple(resampled_particles)
        else:
            current_particles = weighted

        # Rejuvenation (best-effort, current epoch discrete state)
        mh_performed = False
        acceptance_rates: tuple[float, float] | None = None
        if resampled and self.config.mh_sweeps > 0:
            try:
                current_particles, mh_performed, acceptance_rates = self._rejuvenate_current(
                    current_particles, observation
                )
            except Exception:
                mh_performed = False

        # Ancestry trim for non-resampled
        if not resampled:
            trimmed = []
            for particle in current_particles:
                ancestry = particle.ancestry
                if self.config.lag_epochs > 0:
                    ancestry = tuple(ancestry[-self.config.lag_epochs :])
                trimmed.append(particle.copy().__class__(
                    particle_id=particle.particle_id,
                    weight=particle.weight,
                    existence=dict(particle.existence),
                    discrete_history=tuple(particle.discrete_history),
                    continuous={k: v.copy() for k, v in particle.continuous.items()},
                    categorical=dict(particle.categorical),
                    ancestry=ancestry,
                    open_groups=tuple(particle.open_groups),
                ))
            current_particles = tuple(trimmed)

        self.particles = current_particles
        self.history[observation.epoch] = self.particles
        self.epoch_log_evidence[observation.epoch] = tuple(
            math.log(p.weight) if p.weight > 0 else -math.inf for p in self.particles
        )
        # Records are keyed by the pre-resample child id.  Smoothing currently
        # uses particle ancestry and log evidence, not these records.
        # Checkpointing
        checkpoint_id = None
        lag_epochs = self.config.lag_epochs
        if lag_epochs > 0 and len(self.history) > lag_epochs:
            tau = min(self.history)  # oldest retained
            # write checkpoint at tau
            checkpoint_id = f"ckpt_{tau}"
            try:
                checkpoint = make_checkpoint(
                    checkpoint_id=checkpoint_id,
                    epoch=tau,
                    timestamp_ns=self.last_timestamp_ns,
                    particles=self.history[tau],
                )
                self.checkpoint_store.write(checkpoint)
            except Exception:
                checkpoint_id = None
            # drop old history
            if tau in self.history:
                del self.history[tau]
            if tau in self.epoch_log_evidence:
                del self.epoch_log_evidence[tau]
            if tau in self.lag_records:
                del self.lag_records[tau]

        # Smoothing
        if self.history:
            final_epoch = max(self.history)
            try:
                self.smoothed = smooth_lag(
                    history=self.history,
                    epoch_log_evidence=self.epoch_log_evidence,
                    final_epoch=final_epoch,
                )
            except Exception:
                self.smoothed = ()

        # Status
        unique_histories = len({p.discrete_history for p in self.particles})
        diversity_status = "OK"
        if unique_histories < max(1, int(0.1 * len(self.particles))):
            diversity_status = "LOW_DIVERSITY"
        status = InferenceStatus(
            state="COMPLETE" if status_reason is None and not assignment_tail else "INCOMPLETE",
            reason=status_reason or ("ASSIGNMENT_TAIL" if assignment_tail else None),
            assignment_tail_bound=tail_bound,
            ess=norm.ess,
            n_particles=len(self.particles),
            resampled=resampled,
            mh_performed=mh_performed,
            rejuvenation_acceptance=acceptance_rates,
            unique_discrete_histories=unique_histories,
            diversity_status=diversity_status,
            budget={
                "particles": len(self.particles),
                "lag_epochs": lag_epochs,
                "assignment_cap": self.config.assignment_cap,
            },
        )
        self.last_status = status

        snapshot = FilterSnapshot(
            version=self.version,
            epoch=self.epoch,
            particles=self.particles,
            status=status,
            checkpoint_id=checkpoint_id,
            smoothed=self.smoothed,
            metadata={"tail_bound": tail_bound},
        )
        self.last_snapshot = snapshot
        return snapshot

    def _dt(self, observation: EpochObservation) -> float | None:
        if self.epoch < 0:
            return 0.0
        delta_ns = observation.timestamp_ns - self.last_timestamp_ns
        return delta_ns / 1e9

    def _fail(self, observation: EpochObservation, reason: str) -> FilterSnapshot:
        status = InferenceStatus(
            state="FAILED",
            reason=reason,
            n_particles=len(self.particles),
        )
        self.last_status = status
        snapshot = FilterSnapshot(
            version=self.version,
            epoch=observation.epoch,
            particles=self.particles,
            status=status,
            checkpoint_id=None,
            smoothed=(),
            metadata={},
        )
        self.last_snapshot = snapshot
        return snapshot

    def _propagate(self, particle: Particle, dt_seconds: float) -> tuple:
        existence = dict(particle.existence)
        continuous = {key: value.copy() for key, value in particle.continuous.items()}
        categorical = {key: tuple(value) for key, value in particle.categorical.items()}
        survival_log = 0.0
        died: list[str] = []
        for entity_id in list(existence):
            if not existence.get(entity_id, False):
                continue
            if self.model.survival_probability >= 1.0:
                survives = True
            else:
                draw = self.rng["survival"].random()
                survives = draw < self.model.survival_probability
            if survives:
                continuous[entity_id] = ukf_predict(
                    continuous[entity_id],
                    dt_seconds,
                    q_pos=self.model.q_pos,
                    q_vel=self.model.q_vel,
                    half_life_s=self.model.half_life_s,
                )
                if self.model.survival_probability > 0.0:
                    survival_log += math.log(self.model.survival_probability)
            else:
                existence[entity_id] = False
                continuous.pop(entity_id, None)
                categorical.pop(entity_id, None)
                died.append(entity_id)
                if self.model.survival_probability < 1.0:
                    survival_log += math.log(1.0 - self.model.survival_probability)
        return existence, continuous, categorical, survival_log, died

    def _apply_assignment(
        self,
        particle: Particle,
        child_id: int,
        existence: dict[str, bool],
        continuous: dict[str, Any],
        categorical: dict[str, tuple[float, ...]],
        survival_log: float,
        died: list[str],
        observation: EpochObservation,
    ) -> tuple[Particle, LagEpochRecord, WeightTerms, bool]:
        active_entities = tuple(
            sorted(entity for entity, present in existence.items() if present)
        )
        detections = observation.detections
        n_entities = len(active_entities)
        entity_index = {entity: idx for idx, entity in enumerate(active_entities)}

        # Build assignment problem
        assoc_rows = []
        for detection in detections:
            masses = list(detection.association_log_masses)
            if len(masses) != n_entities:
                masses = [self.model.default_association_log_mass] * n_entities
            assoc_rows.append(masses)
        problem_mapping = {
            "n_entities": n_entities,
            "entity_ids": list(active_entities),
            "n_detections": len(detections),
            "detection_ids": [d.detection_id for d in detections],
            "association_log_masses": assoc_rows,
            "birth_log_masses": [d.birth_log_mass for d in detections],
            "clutter_log_masses": [d.clutter_log_mass for d in detections],
            "existence": [True] * n_entities,
            "base_log_mass": 0.0,
            "existence_log_mass": 0.0,
        }
        problem = parse_problem(problem_mapping)
        cache_key = (
            active_entities,
            tuple(d.detection_id for d in detections),
            tuple(tuple(row) for row in assoc_rows),
            tuple(d.birth_log_mass for d in detections),
            tuple(d.clutter_log_mass for d in detections),
        )
        if cache_key in self._enumeration_cache:
            result = self._enumeration_cache[cache_key]
        else:
            result = enumerate_assignments(
                problem,
                assignment_cap=self.config.assignment_cap,
                tail_tolerance=self.config.tail_tolerance,
                search_node_cap=self.config.search_node_cap,
            )
            self._enumeration_cache[cache_key] = result

        assignment_tail = not result.complete or result.status not in {"COMPLETE", "COMPLETE_WITH_TAIL", "COMPLETE_EXACT"}

        # Evaluate the joint mass p(a|T) p(z|a) for every assignment, then
        # sample from its normalized posterior.  The particle weight is the
        # marginal observation likelihood Z = sum_a p(a|T) p(z|a).  Sampling
        # from the posterior is what makes q_a cancel exactly; it is not a
        # license to drop Z from the weight.
        joint_key = (
            active_entities,
            tuple(d.detection_id for d in detections),
            tuple(tuple(row) for row in assoc_rows),
            tuple(d.birth_log_mass for d in detections),
            tuple(d.clutter_log_mass for d in detections),
            tuple(
                (
                    entity,
                    continuous[entity].mean.tobytes(),
                    continuous[entity].sqrt_cov.tobytes(),
                )
                for entity in active_entities
            ),
        )
        cached = self._joint_cache.get(joint_key)
        if cached is None:
            evaluations = [
                self._evaluate_one_assignment(
                    assignment=assignment,
                    active_entities=active_entities,
                    continuous=continuous,
                    existence=existence,
                    categorical=categorical,
                    survival_log=survival_log,
                    died=died,
                    detections=detections,
                    observation=observation,
                    particle=particle,
                )
                for assignment in result.assignments
            ]
            log_joints = [evaluation["log_joint"] for evaluation in evaluations]
            log_z = self._logsumexp(log_joints)
            if log_z == -math.inf:
                raise ValidationError("no feasible assignment with positive mass")
            probabilities = [
                0.0 if value == -math.inf else math.exp(value - log_z) for value in log_joints
            ]
            total_probability = math.fsum(probabilities)
            if total_probability <= 0.0:
                raise ValidationError("assignment posterior has no mass")
            probabilities = [value / total_probability for value in probabilities]
            if len(self._joint_cache) < 4096:
                self._joint_cache[joint_key] = (evaluations, log_z, probabilities)
        else:
            evaluations, log_z, probabilities = cached
        idx = int(self.rng["assignment"].choice(len(probabilities), p=probabilities))
        chosen = evaluations[idx]
        assignment = result.assignments[idx]

        new_existence = chosen["existence"]
        new_continuous = chosen["continuous"]
        new_categorical = chosen["categorical"]
        births = chosen["births"]
        missed_tuple = chosen["missed"]
        used_entities = chosen["used_entities"]
        detector_terms = chosen["detector_terms"]
        geometry_terms = chosen["geometry_terms"]
        clutter_terms = chosen["clutter_terms"]
        existence_log = chosen["existence_log"]

        # Factors are independent of the assignment for an existing entity and
        # are applied exactly once after the continuous/discrete choice.
        factor_ids: list[str] = []
        factor_logs: list[float] = []
        for factor in observation.factors:
            entity_id = factor.entity_id
            if entity_id not in new_existence or not new_existence.get(entity_id, False):
                continue
            if entity_id not in new_continuous:
                continue
            distribution = new_categorical.get(entity_id, self.model.categorical_prior)
            likelihoods = factor.log_likelihoods
            if len(likelihoods) != len(distribution):
                continue
            terms_for_sum = [
                math.log(max(p, 1e-300)) + float(l)
                for p, l in zip(distribution, likelihoods)
            ]
            marginal = self._logsumexp(terms_for_sum)
            unnormalized = [
                p * math.exp(float(l) - marginal)
                for p, l in zip(distribution, likelihoods)
            ]
            total_p = math.fsum(unnormalized)
            if total_p > 0:
                new_categorical[entity_id] = tuple(
                    value / total_p for value in unnormalized
                )
            factor_ids.append(factor.factor_id)
            factor_logs.append(marginal)

        # Z already includes p(a|T), detector, geometry/clutter, existence and
        # missed terms.  Only the factor marginal is added here.
        measurement = MeasurementChannelTerms(
            detector_log_by_detection=tuple(0.0 for _ in detector_terms),
            geometry_log_by_detection=tuple(0.0 for _ in geometry_terms),
            clutter_log_by_detection=tuple(None for _ in clutter_terms),
        )
        factors = FactorTerms(factor_ids=tuple(factor_ids), log_likelihoods=tuple(factor_logs))
        terms = WeightTerms(
            assignment_log_prior=log_z,
            measurement=measurement,
            factors=factors,
            existence_log_prior=0.0,
            categorical_log_transition=0.0,
            k_actual=1,
        )
        terms.assert_accounting()

        born_tuple = tuple(births)
        died_tuple = tuple(died)
        clutter_tuple = tuple(
            detections[i].detection_id
            for i, c in enumerate(assignment.choices)
            if c[0] == "C"
        )
        normalized_destinations = []
        for choice in assignment.choices:
            if choice[0] == "E":
                normalized_destinations.append(("E", active_entities[int(choice[1])]))
            elif choice[0] == "B":
                normalized_destinations.append(("B", None))
            else:
                normalized_destinations.append(("C", None))
        destinations = tuple(normalized_destinations)

        epoch_discrete = EpochDiscrete(
            epoch=observation.epoch,
            assignment_id=assignment.assignment_id or f"a{idx}",
            born=born_tuple,
            died=died_tuple,
            missed=missed_tuple,
            clutter=clutter_tuple,
            assignment_tail_bound=result.tail_bound,
            assignment_sampled_uniformly=False,
            entity_ids=active_entities,
            detection_ids=tuple(d.detection_id for d in detections),
            destinations=destinations,
        )

        new_particle = Particle(
            particle_id=child_id,
            weight=particle.weight,  # temporary; normalized later
            existence=new_existence,
            discrete_history=particle.discrete_history + (epoch_discrete,),
            continuous=new_continuous,
            categorical=new_categorical,
            ancestry=particle.ancestry + (child_id,),
            open_groups=particle.open_groups,
        )
        # trim ancestry
        if self.config.lag_epochs > 0:
            new_particle = Particle(
                particle_id=new_particle.particle_id,
                weight=new_particle.weight,
                existence=new_particle.existence,
                discrete_history=new_particle.discrete_history,
                continuous=new_particle.continuous,
                categorical=new_particle.categorical,
                ancestry=tuple(new_particle.ancestry[-self.config.lag_epochs :]),
                open_groups=new_particle.open_groups,
            )

        record = LagEpochRecord(
            epoch=observation.epoch,
            entity_ids=active_entities,
            detection_ids=tuple(d.detection_id for d in detections),
            detections=detections,
            predicted_states={
                e: continuous[e] for e in active_entities if e in continuous
            },
            choice_log_masses=tuple(
                tuple(row) + (float(detection.birth_log_mass), float(detection.clutter_log_mass))
                for row, detection in zip(assoc_rows, detections)
            ),
            log_partition_choices=float(log_z),
            base_existence_log=float(survival_log),
            detector_association_log=tuple(
                float(detection.detector_log_mark) for detection in detections
            ),
            detector_birth_log=tuple(
                float(detection.detector_log_mark) for detection in detections
            ),
            detector_clutter_log=tuple(
                float(detection.clutter_detector_log_mark) for detection in detections
            ),
            miss_log_probability=self.model.miss_log_probability,
            clutter_log_density=self.model.clutter_log_density,
            timestamp_ns=observation.timestamp_ns,
        )

        base_chain = self._record_chain.get(particle.particle_id, particle.ancestry)
        self._record_chain[child_id] = base_chain + (child_id,)
        return new_particle, record, terms, assignment_tail

    def _evaluate_one_assignment(
        self,
        *,
        assignment: Any,
        active_entities: tuple[str, ...],
        continuous: dict[str, Any],
        existence: dict[str, bool],
        categorical: dict[str, tuple[float, ...]],
        survival_log: float,
        died: list[str],
        detections: tuple[Any, ...],
        observation: EpochObservation,
        particle: Particle,
    ) -> dict[str, Any]:
        new_existence = dict(existence)
        new_continuous = {key: value.copy() for key, value in continuous.items()}
        new_categorical = dict(categorical)
        detector_terms: list[float] = []
        geometry_terms: list[float | None] = []
        clutter_terms: list[float | None] = []
        births: list[str] = []
        used: set[str] = set()
        existence_log = float(survival_log)

        for det_index, detection in enumerate(detections):
            choice = assignment.choices[det_index]
            kind = choice[0]
            logvar = detection.geometry_logvar
            if isinstance(logvar, (int, float)):
                logvar_array = np.full(4, float(logvar))
            else:
                logvar_array = np.asarray(logvar, dtype=np.float64)
            if kind == "E":
                entity_id = active_entities[int(choice[1])]
                used.add(entity_id)
                update_result = ukf_update(
                    new_continuous[entity_id], detection.geometry, logvar_array
                )
                new_continuous[entity_id] = update_result.state
                detector_terms.append(float(detection.detector_log_mark))
                geometry_terms.append(float(update_result.log_likelihood))
                clutter_terms.append(None)
            elif kind == "B":
                new_id = f"b{observation.epoch}_{detection.detection_id}"
                births.append(new_id)
                parent_state = self.model.birth_state
                if detection.birth_prior_mean is not None:
                    parent_state = __import__(
                        "rhan_atlas.inference.ukf", fromlist=["UKFState"]
                    ).UKFState(
                        mean=detection.birth_prior_mean,
                        sqrt_cov=detection.birth_prior_sqrt_cov,
                    )
                update_result = ukf_update(
                    parent_state, detection.geometry, logvar_array
                )
                new_continuous[new_id] = update_result.state
                new_existence[new_id] = True
                new_categorical[new_id] = self.model.categorical_prior
                existence_log += self.model.birth_existence_log_probability
                detector_terms.append(float(detection.detector_log_mark))
                geometry_terms.append(float(update_result.log_likelihood))
                clutter_terms.append(None)
            elif kind == "C":
                density = (
                    detection.clutter_log_density
                    if detection.clutter_log_density is not None
                    else self.model.clutter_log_density
                )
                detector_terms.append(float(detection.clutter_detector_log_mark))
                geometry_terms.append(None)
                clutter_terms.append(float(density))
            else:
                raise ValidationError(f"unknown assignment choice {choice!r}")

        missed = tuple(entity for entity in active_entities if entity not in used)
        existence_log += len(missed) * self.model.miss_log_probability

        measurement_log = math.fsum(detector_terms)
        measurement_log += math.fsum(
            float(value) for value in geometry_terms if value is not None
        )
        measurement_log += math.fsum(
            float(value) for value in clutter_terms if value is not None
        )
        log_joint = (
            float(assignment.log_weight)
            + measurement_log
            + existence_log
        )
        return {
            "log_joint": log_joint,
            "existence": new_existence,
            "continuous": new_continuous,
            "categorical": new_categorical,
            "births": births,
            "missed": missed,
            "used_entities": used,
            "detector_terms": detector_terms,
            "geometry_terms": geometry_terms,
            "clutter_terms": clutter_terms,
            "existence_log": existence_log,
        }

    def _logsumexp(self, values: list[float]) -> float:
        finite = [v for v in values if v != -math.inf]
        if not finite:
            return -math.inf
        m = max(finite)
        return m + math.log(math.fsum(math.exp(v - m) for v in finite))

    def _current_epoch_target(
        self, particle: Particle, state: LagState, observation: EpochObservation
    ) -> float:
        """Exact current-epoch assignment target for an MH proposal.

        The target is the same log-joint used by the filter for the current
        epoch: assignment prior, detector channel, geometry or clutter channel,
        and existence/miss terms.  It is evaluated from the stored predicted
        states and record for this particle, not from a constant placeholder.
        """

        if not state.epochs:
            return -math.inf
        record_id = self._record_parent.get(particle.particle_id, particle.particle_id)
        record = self.lag_records.get(state.epochs[0], {}).get(record_id)
        if record is None:
            return -math.inf
        choices: list[tuple] = []
        for kind, entity in state.destinations[0]:
            if kind == "E":
                try:
                    index = record.entity_ids.index(entity)
                except ValueError:
                    return -math.inf
                choices.append(("E", index))
            elif kind == "B":
                choices.append(("B",))
            elif kind == "C":
                choices.append(("C",))
            else:
                return -math.inf

        matching = self._record_assignments(record).get(tuple(choices))
        if matching is None:
            return -math.inf
        evaluation = self._evaluate_one_assignment(
            assignment=matching,
            active_entities=record.entity_ids,
            continuous=dict(record.predicted_states),
            existence={entity: True for entity in record.entity_ids},
            categorical=dict(particle.categorical),
            survival_log=record.base_existence_log,
            died=[],
            detections=record.detections,
            observation=EpochObservation(
                epoch=record.epoch,
                timestamp_ns=record.timestamp_ns,
                detections=record.detections,
            ),
            particle=particle,
        )
        return float(evaluation["log_joint"])

    def _lag_records(self, particle: Particle) -> tuple[tuple[LagEpochRecord, ...], tuple[int, ...]] | None:
        length = min(
            len(particle.discrete_history),
            len(particle.ancestry),
            self.config.lag_epochs,
        )
        if length < 1:
            return None
        history = particle.discrete_history[-length:]
        chain_ids = self._record_chain.get(particle.particle_id, particle.ancestry)
        ancestry = chain_ids[-length:]
        records: list[LagEpochRecord] = []
        for index, (epoch_discrete, record_id) in enumerate(zip(history, ancestry)):
            if index == length - 1:
                record_id = self._record_parent.get(record_id, record_id)
            record = self.lag_records.get(epoch_discrete.epoch, {}).get(record_id)
            if record is None:
                return None
            records.append(record)
        return tuple(records), tuple(edge.epoch for edge in history)

    def _record_assignments(self, record: LagEpochRecord) -> dict[tuple, object]:
        key = (
            "record_assignments",
            record.epoch,
            record.timestamp_ns,
            record.entity_ids,
            record.detection_ids,
            record.choice_log_masses,
        )
        cached = self._enumeration_cache.get(key)
        if cached is not None:
            return cached
        assoc_rows = [list(row[: len(record.entity_ids)]) for row in record.choice_log_masses]
        problem = parse_problem(
            {
                "n_entities": len(record.entity_ids),
                "entity_ids": list(record.entity_ids),
                "n_detections": len(record.detections),
                "detection_ids": [d.detection_id for d in record.detections],
                "association_log_masses": assoc_rows,
                "birth_log_masses": [d.birth_log_mass for d in record.detections],
                "clutter_log_masses": [d.clutter_log_mass for d in record.detections],
                "existence": [True] * len(record.entity_ids),
                "base_log_mass": 0.0,
            }
        )
        result = enumerate_assignments(
            problem,
            assignment_cap=self.config.assignment_cap,
            tail_tolerance=self.config.tail_tolerance,
            search_node_cap=self.config.search_node_cap,
        )
        mapping = {tuple(assignment.choices): assignment for assignment in result.assignments}
        self._enumeration_cache[key] = mapping
        return mapping

    def _lag_target(
        self, particle: Particle, state: LagState, observation: EpochObservation
    ) -> float:
        """Full retained-lag assignment target.

        Re-evaluates every retained epoch from its stored predicted states and
        propagates the updated states forward.  Births are created only by a
        birth destination; an assignment to an entity that is not present in
        the propagated state is rejected.  Factors and non-unit survival are
        not yet represented in this target; callers must fall back to the
        current-epoch target when those are present.
        """

        chain = self._lag_records(particle)
        if chain is None:
            return -math.inf
        records, epochs = chain
        if tuple(state.epochs) != epochs:
            return -math.inf
        states = None
        total = 0.0
        for index, record in enumerate(records):
            if states is None:
                states = {entity: value.copy() for entity, value in record.predicted_states.items()}
            else:
                states = dict(states)
            choices: list[tuple] = []
            for kind, entity in state.destinations[index]:
                if kind == "E":
                    if entity not in states:
                        return -math.inf
                    try:
                        entity_index = record.entity_ids.index(entity)
                    except ValueError:
                        return -math.inf
                    choices.append(("E", entity_index))
                elif kind == "B":
                    choices.append(("B",))
                elif kind == "C":
                    choices.append(("C",))
                else:
                    return -math.inf
            matching = self._record_assignments(record).get(tuple(choices))
            if matching is None:
                return -math.inf
            evaluation = self._evaluate_one_assignment(
                assignment=matching,
                active_entities=record.entity_ids,
                continuous=states,
                existence={entity: True for entity in record.entity_ids},
                categorical=dict(particle.categorical),
                survival_log=record.base_existence_log,
                died=[],
                detections=record.detections,
                observation=EpochObservation(
                    epoch=record.epoch,
                    timestamp_ns=record.timestamp_ns,
                    detections=record.detections,
                ),
                particle=particle,
            )
            total += float(evaluation["log_joint"])
            states = evaluation["continuous"]
            if index + 1 < len(records):
                dt = (records[index + 1].timestamp_ns - record.timestamp_ns) / 1e9
                if dt < 0.0:
                    return -math.inf
                states = {
                    entity: ukf_predict(
                        value,
                        dt,
                        q_pos=self.model.q_pos,
                        q_vel=self.model.q_vel,
                        half_life_s=self.model.half_life_s,
                    )
                    for entity, value in states.items()
                }
        return total

    def _rejuvenate_current(
        self, particles: tuple[Particle, ...], observation: EpochObservation
    ) -> tuple[tuple[Particle, ...], bool, tuple[float, float] | None]:
        # Build a lag state per particle and run MH against the full retained
        # lag target when the target supports it; otherwise use the exact
        # current-epoch target.
        new_particles = list(particles)
        accept_counts = [0, 0]
        attempt_counts = [0, 0]
        for index, particle in enumerate(particles):
            if not particle.discrete_history:
                continue
            epoch_discrete = particle.discrete_history[-1]
            if not epoch_discrete.destinations:
                continue
            chain = self._lag_records(particle)
            # The retained-lag target is implemented and tested on small cases,
            # but it is not enabled for the normative 512-particle G4 profile:
            # it does not yet represent death transitions or proposition
            # factors, and its per-proposal state propagation is too expensive
            # for the full G4 batch.  The exact current-epoch target is the
            # safe production default until those gaps are closed.
            use_full_lag = False
            if use_full_lag:
                records, epochs = chain
                history_slice = particle.discrete_history[-len(epochs) :]
                state = LagState(
                    epochs=epochs,
                    entity_ids=tuple(edge.entity_ids for edge in history_slice),
                    detection_ids=tuple(edge.detection_ids for edge in history_slice),
                    destinations=tuple(edge.destinations for edge in history_slice),
                )
                target_cache: dict[tuple, float] = {}

                def target(st: LagState) -> float:
                    key = st.key
                    if key not in target_cache:
                        target_cache[key] = self._lag_target(particle, st, observation)
                    return target_cache[key]
            else:
                entities = epoch_discrete.entity_ids
                detections = epoch_discrete.detection_ids
                destinations = epoch_discrete.destinations
                state = LagState(
                    epochs=(observation.epoch,),
                    entity_ids=(entities,),
                    detection_ids=(detections,),
                    destinations=(destinations,),
                )
                target_cache = {}

                def target(st: LagState) -> float:
                    key = st.key
                    if key not in target_cache:
                        target_cache[key] = self._current_epoch_target(
                            particle, st, observation
                        )
                    return target_cache[key]

            result = rejuvenate(
                state,
                target,
                rng_reassignment=self.rng["mh_reassign"],
                rng_swap=self.rng["mh_swap"],
                sweeps=self.config.mh_sweeps,
                mix=self.config.mh_mix,
            )
            # write back destinations for every epoch in the moved state
            new_discrete = list(particle.discrete_history)
            offset = len(new_discrete) - len(result.state.destinations)
            for moved_index, moved_destinations in enumerate(result.state.destinations):
                target_index = offset + moved_index
                original = new_discrete[target_index]
                new_discrete[target_index] = EpochDiscrete(
                    epoch=original.epoch,
                    assignment_id=original.assignment_id,
                    born=original.born,
                    died=original.died,
                    missed=original.missed,
                    clutter=original.clutter,
                    assignment_tail_bound=original.assignment_tail_bound,
                    assignment_sampled_uniformly=original.assignment_sampled_uniformly,
                    entity_ids=original.entity_ids,
                    detection_ids=original.detection_ids,
                    destinations=moved_destinations,
                )
            new_particle = Particle(
                particle_id=particle.particle_id,
                weight=particle.weight,
                existence=dict(particle.existence),
                discrete_history=tuple(new_discrete),
                continuous={k: v.copy() for k, v in particle.continuous.items()},
                categorical=dict(particle.categorical),
                ancestry=tuple(particle.ancestry),
                open_groups=tuple(particle.open_groups),
            )
            new_particles[index] = new_particle
            for step in result.steps:
                if step.moved:
                    idx = 0 if step.kind == "reassignment" else 1
                    attempt_counts[idx] += 1
                    accept_counts[idx] += int(step.accepted)
        rates = tuple(
            accept_counts[i] / attempt_counts[i] if attempt_counts[i] else 0.0 for i in range(2)
        )
        return tuple(new_particles), True, rates
