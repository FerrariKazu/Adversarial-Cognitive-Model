"""Configuration of extension stage S12 (looped world model, D-160..169 operating defaults, no gate thresholds)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..core.config import BaseConfig
from ..core.errors import ConfigError


@dataclass(frozen=True)
class LoopedWMConfig(BaseConfig):
    feature_from: str = "S2"
    history: int = 3
    max_ahead: int = 2
    n_loops: int = 3
    d_model: int = 48
    d_latent: int = 12
    weight_scheme: str = "uniform"          # uniform | linear
    exit_policy: str = "fixed"              # fixed | uncertainty
    exit_depth: int = 1
    exit_threshold: Optional[float] = None  # required when exit_policy == "uncertainty"
    n_members: int = 1
    vis_weight: float = 1.0
    n_boot: int = 300
    train_drop_prob: float = 0.2
    eval_drop_prob: float = 0.4
    nominal_level: float = 0.95
    gru_baseline: bool = False
    train: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.feature_from not in ("S0", "S2"):
            raise ConfigError("feature_from must be S0 or S2")
        if not (0.0 <= self.train_drop_prob < 1.0 and 0.0 <= self.eval_drop_prob < 1.0):
            raise ConfigError("drop probabilities must be in [0, 1)")
        if self.n_members < 1:
            raise ConfigError("n_members must be >= 1")
        if self.history < 1 or self.max_ahead < 1:
            raise ConfigError("history and max_ahead must be >= 1")
        if self.n_loops < 1:
            raise ConfigError("n_loops must be >= 1")
        if self.weight_scheme not in ("uniform", "linear"):
            raise ConfigError("weight_scheme must be uniform or linear")
        if self.exit_policy not in ("fixed", "uncertainty"):
            raise ConfigError("exit_policy must be fixed or uncertainty")
        if self.exit_depth < 1:
            raise ConfigError("exit_depth must be >= 1")
        if self.exit_policy == "uncertainty" and (self.exit_threshold is None or float(self.exit_threshold) <= 0.0):
            raise ConfigError("exit_policy='uncertainty' requires explicit exit_threshold > 0")
        if self.gru_baseline:
            raise ConfigError("the looped GRU variant is not implemented; set gru_baseline=false")
