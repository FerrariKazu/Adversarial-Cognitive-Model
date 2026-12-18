"""Structured (JSON-lines) logging used by training, orchestration and evaluation."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional


class JsonlLogger:
    """Append-only metrics/event log. Each line is a JSON object with a UTC timestamp."""

    def __init__(self, path: Optional[str | Path] = None, echo: bool = True, name: str = "rhan"):
        self.path = Path(path) if path else None
        self.echo = echo
        self.name = name
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._py = logging.getLogger(name)
        if not self._py.handlers:
            h = logging.StreamHandler(sys.stdout)
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self._py.addHandler(h)
            self._py.setLevel(logging.INFO)

    def event(self, kind: str, **fields: Any) -> Dict[str, Any]:
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind, **fields}
        line = json.dumps(rec, default=_default, sort_keys=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if self.echo:
            self._py.info(line[:400])
        return rec

    def metrics(self, step: int, **m: float) -> Dict[str, Any]:
        return self.event("metrics", step=int(step), **{k: float(v) for k, v in m.items()})


def _default(o: Any):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


def get_logger(name: str = "rhan") -> logging.Logger:
    return logging.getLogger(name)
