"""Fixed-lag smoothing over the retained particle history."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from rhan_atlas.belief.types import SmoothedMarginal
from rhan_atlas.inference.particles import Particle


@dataclass(frozen=True)
class SmoothingConfig:
    low_diversity_threshold_fraction: float = 0.10


def smooth_epoch(
    *,
    target_epoch: int,
    history: Mapping[int, Sequence[Particle]],
    epoch_log_evidence: Mapping[int, Sequence[float]],
    final_epoch: int,
    config: SmoothingConfig = SmoothingConfig(),
) -> SmoothedMarginal:
    if target_epoch not in history:
        raise ValueError(f"epoch {target_epoch} is not retained")
    if final_epoch < target_epoch:
        raise ValueError("final_epoch must not precede target_epoch")
    final_particles = tuple(history[final_epoch])
    target_particles = tuple(history[target_epoch])
    by_id = {particle.particle_id: particle for particle in target_particles}

    weights: dict[int, float] = {}
    for final_particle in final_particles:
        ancestry = final_particle.ancestry
        offset = final_epoch - target_epoch
        position = -(offset + 1)
        if offset < 0 or abs(position) > len(ancestry):
            continue
        ancestor_id = ancestry[position]
        ancestor = by_id.get(ancestor_id)
        if ancestor is None or ancestor.weight <= 0.0:
            continue
        log_weight = math.log(ancestor.weight)
        valid = True
        for step in range(1, offset + 1):
            ancestor_position = -(offset - step + 1)
            if abs(ancestor_position) > len(ancestry):
                valid = False
                break
            epoch = target_epoch + step
            ancestor_id_at_epoch = ancestry[ancestor_position]
            epoch_particles = tuple(history[epoch])
            ids = [particle.particle_id for particle in epoch_particles]
            if ancestor_id_at_epoch not in ids:
                valid = False
                break
            evidence_index = ids.index(ancestor_id_at_epoch)
            evidence = epoch_log_evidence[epoch][evidence_index]
            if not math.isfinite(evidence):
                valid = False
                break
            log_weight += float(evidence)
        if not valid:
            continue
        ancestor_id = ancestry[position]
        weights[ancestor_id] = weights.get(ancestor_id, 0.0) + math.exp(log_weight)

    total = math.fsum(weights.values())
    if total <= 0.0 or not math.isfinite(total):
        return SmoothedMarginal(
            epoch=target_epoch,
            weights_by_particle_id={},
            unique_ancestors=0,
            status="DEPLETED",
        )
    normalized = {key: value / total for key, value in weights.items()}
    unique = len(normalized)
    threshold = max(1, int(config.low_diversity_threshold_fraction * len(target_particles)))
    status = "LOW_DIVERSITY" if unique < threshold else "OK"
    return SmoothedMarginal(
        epoch=target_epoch,
        weights_by_particle_id=normalized,
        unique_ancestors=unique,
        status=status,
    )


def smooth_lag(
    *,
    history: Mapping[int, Sequence[Particle]],
    epoch_log_evidence: Mapping[int, Sequence[float]],
    final_epoch: int,
    config: SmoothingConfig = SmoothingConfig(),
) -> tuple[SmoothedMarginal, ...]:
    result = []
    for target_epoch in sorted(history):
        result.append(
            smooth_epoch(
                target_epoch=target_epoch,
                history=history,
                epoch_log_evidence=epoch_log_evidence,
                final_epoch=final_epoch,
                config=config,
            )
        )
    return tuple(result)


__all__ = ["SmoothingConfig", "smooth_epoch", "smooth_lag"]
