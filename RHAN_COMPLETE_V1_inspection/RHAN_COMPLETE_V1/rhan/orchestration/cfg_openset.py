"""Configuration of stage S10 (open-set / unseen-part rejection, D-060)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from ..core.config import BaseConfig
from ..core.errors import ConfigError


@dataclass(frozen=True)
class OpenSetConfig(BaseConfig):
    logits_from: str = "S2"                       # S1 (global head) | S2 (object head): the head whose features and logits are scored
    scorers: Tuple[str, ...] = ("maha", "knn", "max_logit", "energy")
    k_nn: int = 5
    ref_max: int = 20000                          # kNN reference rows (a seeded subsample of TRAIN)
    n_folds: int = 5                              # leave-class-out folds for the threshold
    holdout_fraction: float = 0.2
    target_novel_accept: float = 0.2              # operating-point policy: share of PSEUDO-novel rows allowed to pass (an input, not an estimate)
    known_false_flag: float = 0.05                # false-alarm budget on known CALIB rows for the single-scorer arms
    seq_fraction: float = 0.5                     # a sequence is UNFAMILIAR when this share of its views is flagged
    target_coverage: float = 0.8                  # coverage of the V1 acceptance rule the arms are compared against (calibrated max-prob, CALIB quantile)
    n_boot: int = 300

    def validate(self) -> None:
        if self.logits_from not in ("S1", "S2"):
            raise ConfigError("logits_from must be S1 or S2")
        bad = set(self.scorers) - {"maha", "knn", "max_logit", "energy"}
        if bad or not {"maha", "knn"} <= set(self.scorers):
            raise ConfigError("scorers must be drawn from maha|knn|max_logit|energy and include maha and knn (the combined rule needs both)")
        if not (0.0 < self.target_novel_accept < 1.0 and 0.0 < self.known_false_flag < 0.5 and 0.0 < self.target_coverage <= 1.0 and 0.0 < self.seq_fraction <= 1.0):
            raise ConfigError("target_novel_accept in (0,1), known_false_flag in (0,0.5), target_coverage in (0,1], seq_fraction in (0,1]")
        if self.k_nn < 1 or self.n_folds < 1:
            raise ConfigError("k_nn and n_folds must be >= 1")
