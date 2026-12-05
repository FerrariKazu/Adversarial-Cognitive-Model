"""Independent exact fixed-horizon smoother for small discrete problems.

The reference enumerates every assignment history and keeps the post-update
Gaussian state at every epoch.  Marginalising those histories over the final
posterior is the exact fixed-interval smoother for the enumerated domain.  It
does not import the production filter, particle, or smoothing modules.

Supported domain: at most two epochs, no proposition factors, and small enough
enumeration to fit ``assignment_cap``.  It is not a general FL-RBPF smoother.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from rhan_atlas.verification.flrbpf_reference import ExactPosterior, exact_posterior


@dataclass(frozen=True)
class ExactSmoothedPosterior:
    epochs: tuple[int, ...]
    detection_marginals: tuple[dict[str, dict[str, float]], ...]
    continuous_marginals: tuple[dict[str, tuple[np.ndarray, np.ndarray]], ...]
    normalised_weights: tuple[float, ...]

    def discrete(self, epoch_index: int) -> dict[str, dict[str, float]]:
        return self.detection_marginals[epoch_index]

    def continuous(self, epoch_index: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return self.continuous_marginals[epoch_index]


def exact_smoother(
    *,
    initial_entities: Sequence[Any],
    observations: Sequence[Any],
    model: Any,
    assignment_cap: int = 256,
) -> ExactSmoothedPosterior:
    posterior: ExactPosterior = exact_posterior(
        initial_entities=initial_entities,
        observations=observations,
        model=model,
        assignment_cap=assignment_cap,
    )
    return ExactSmoothedPosterior(
        epochs=tuple(observation.epoch for observation in observations),
        detection_marginals=posterior.detection_marginals,
        continuous_marginals=posterior.continuous_marginals,
        normalised_weights=posterior.normalised_weights,
    )


__all__ = ["ExactSmoothedPosterior", "exact_smoother"]
