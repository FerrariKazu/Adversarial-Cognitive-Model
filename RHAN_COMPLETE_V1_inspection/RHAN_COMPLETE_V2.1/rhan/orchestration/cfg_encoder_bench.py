"""Configuration of extension stage S13 (encoder bench, report-only; not in run_all)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from ..core.config import BaseConfig
from ..core.errors import ConfigError


@dataclass(frozen=True)
class EncoderBenchConfig(BaseConfig):
    encoders: Tuple[str, ...] = ("dinov2-b14",)
    license_acknowledged: bool = False
    image_size: int = 224                  # operating default for the bench; overridable (518 on larger cards)
    patch_size_override: int = 0           # 0 = adapter default
    n_boot: int = 300
    measure_speed: bool = True
    run_openset: bool = True
    max_rows: int = 2000                   # seeded subsample bound (RAM/disk)
    batch_size: int = 32
    device: str = "cpu"
    train: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.encoders:
            raise ConfigError("encoders must not be empty")
        if self.image_size < 16 or self.max_rows < 1 or self.batch_size < 1:
            raise ConfigError("image_size, max_rows and batch_size must be positive")
        if self.patch_size_override < 0:
            raise ConfigError("patch_size_override must be >= 0")
