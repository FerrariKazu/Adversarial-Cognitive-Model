"""Thin wrapper around the optional ``ADEval`` package (NOT a core dependency).

``evaluate_with_adeval`` runs the ADEval CLI via ``subprocess`` (no shell) and
returns its stdout. It raises ``DependencyUnavailable`` if ``adeval`` is not
installed, and ``RealIADError`` (with captured stderr) if the CLI exits
non-zero. ``write_adeval_pickle`` builds the pickle ADEval consumes.

Note: ADEval needs torch only for the CUDA accumulator; the CLI path works on
CPU (metrics fall back to the CPU implementation).
"""
from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..core.errors import DependencyUnavailable
from .realiad import RealIADError

DEFAULT_SAMPLE_KEY_PATTERN = r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C[0-9]_"


def evaluate_with_adeval(
    result_pkl,
    sample_key_pattern: str = DEFAULT_SAMPLE_KEY_PATTERN,
    expected_views=None,
    remove_prefix=None,
    add_prefix=None,
    evaluate_size=None,
    nstrips: int = 1000,
) -> Any:
    try:
        import adeval  # type: ignore  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise DependencyUnavailable(
            "ADEval is not installed; install with `python3 -m pip install ADEval`. "
            "RHAN does not reimplement its metrics."
        ) from e

    argv = [sys.executable, "-m", "adeval", str(result_pkl)]
    if sample_key_pattern is not None:
        argv += ["--sample_key_pat", str(sample_key_pattern)]
    if expected_views is not None:
        argv += ["--expected_views_per_sample", str(expected_views)]
    if remove_prefix is not None:
        argv += ["--remove_prefix", str(remove_prefix)]
    if add_prefix is not None:
        argv += ["--add_prefix", str(add_prefix)]
    if evaluate_size is not None:
        argv += ["--evaluate_size", str(evaluate_size)]
    if nstrips is not None:
        argv += ["--nstrips", str(nstrips)]

    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RealIADError(f"adeval failed (exit {proc.returncode}): {proc.stderr}")
    return proc.stdout


def write_adeval_pickle(path_to_result, out_pkl) -> Path:
    """Build the dict ADEval consumes and pickle it to ``out_pkl``.

    ``path_to_result`` may be a JSON file (list of records with keys
    ``image_path``, ``anomap`` (path to a .npy or inline list), ``score``,
    ``mask_path``) or a directory containing ``scores.json``.
    """
    import numpy as np

    p = Path(path_to_result)
    if p.is_dir():
        sf = p / "scores.json"
        if not sf.exists():
            raise RealIADError(f"scores.json not found in {p}")
        records = json.loads(sf.read_text(encoding="utf-8"))
    elif p.suffix.lower() == ".json":
        records = json.loads(p.read_text(encoding="utf-8"))
    else:
        raise RealIADError(f"unsupported result path: {p}")

    if not isinstance(records, list):
        raise RealIADError("result records must be a JSON list")

    out: dict = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise RealIADError("each record must be an object")
        img = rec.get("image_path")
        if not img:
            raise RealIADError("record missing image_path")
        anomap = rec.get("anomap")
        if isinstance(anomap, str):
            anomap = np.load(anomap)
        else:
            anomap = np.asarray(anomap)
        if "score" not in rec or rec.get("score") is None:
            raise RealIADError(f"record for {img!r} is missing 'score'")
        try:
            score = float(rec["score"])
        except (TypeError, ValueError) as e:
            raise RealIADError(f"record for {img!r} has a non-numeric score: {rec['score']!r}") from e
        if not math.isfinite(score):
            raise RealIADError(f"record for {img!r} has a non-finite score: {rec['score']!r}")
        mask = rec.get("mask_path", None)
        out[str(img)] = (anomap, score, mask)

    out_p = Path(out_pkl)
    with out_p.open("wb") as f:
        pickle.dump(out, f)
    return out_p
