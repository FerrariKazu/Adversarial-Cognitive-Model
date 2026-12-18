"""Thin wrapper around the optional ``ADEval`` package (NOT a core dependency).

``evaluate_with_adeval`` imports ``adeval`` lazily and raises ``DependencyUnavailable``
if it is not installed. It does not reimplement ADEval's metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.errors import DependencyUnavailable

DEFAULT_SAMPLE_KEY_PATTERN = r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_"


def evaluate_with_adeval(result_pkl, sample_key_pattern: str = DEFAULT_SAMPLE_KEY_PATTERN) -> Any:
    try:
        import adeval  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise DependencyUnavailable(
            "ADEval is not installed; install with `python3 -m pip install ADEval`. "
            "RHAN does not reimplement its metrics."
        ) from e

    # Try common entry points without assuming a specific API version.
    for attr in ("evaluate", "eval", "run", "main"):
        fn = getattr(adeval, attr, None)
        if callable(fn):
            try:
                return fn(str(result_pkl), sample_key_pattern=sample_key_pattern)
            except TypeError:
                try:
                    return fn(str(result_pkl))
                except Exception as e:  # noqa: BLE001
                    raise DependencyUnavailable(f"ADEval call failed: {e}") from e
    raise DependencyUnavailable("ADEval is installed but no supported entry point was found")