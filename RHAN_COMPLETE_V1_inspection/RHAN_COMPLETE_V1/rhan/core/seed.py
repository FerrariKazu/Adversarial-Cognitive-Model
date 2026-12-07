"""Deterministic seeding and RNG state capture (used by checkpoints)."""
from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def derive_seed(*parts: Any) -> int:
    """Stable 31-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    import hashlib
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def capture_rng_state() -> Dict[str, Any]:
    st: Dict[str, Any] = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch
        st["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            st["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:  # pragma: no cover
        pass
    return st


def restore_rng_state(st: Dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    try:
        import torch
        if "torch_cpu" in st:
            torch.set_rng_state(st["torch_cpu"].cpu() if hasattr(st["torch_cpu"], "cpu") else st["torch_cpu"])
        if "torch_cuda" in st and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() if hasattr(s, "cpu") else s for s in st["torch_cuda"]])
    except ImportError:  # pragma: no cover
        pass
