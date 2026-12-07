"""Shared helpers for the examples (argument parsing, loading a finished run).  Not part of the library."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(ROOT))

RUN_HELP = ("a finished run directory (stages S0-S9 DONE).  Make a smoke one in a few minutes on a CPU:\n"
            "  python -m rhan.orchestration.cli train --config configs/integrated/smoke_cpu.yaml --run-dir runs/smoke")


def parse(doc: str, sequences: Optional[int] = None, extra=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help=RUN_HELP)
    if sequences is not None:
        ap.add_argument("--sequences", type=int, default=sequences, help="how many recorded DEV-eval sequences to load")
    for a in (extra or []):
        ap.add_argument(*a[0], **a[1])
    return ap.parse_args()


def load(run_dir: str, n_sequences: int = 3, **kw):
    """The system and its DEV-eval replay pools (read-only).  Only DEV-eval sequences are reachable here: the sealed TEST partition is not."""
    from rhan.core.errors import RHANError
    from rhan.orchestration.evaluate import dev_replay
    try:
        return dev_replay(run_dir, n_sequences=n_sequences, **kw)
    except RHANError as e:                                      # a missing or unfinished run is the usual mistake: say so, with the way out, not a traceback
        raise SystemExit(f"error: {e}\n\n{RUN_HELP}") from None


def show(dec) -> str:
    return f"{dec.decision.value:<16} top={dec.top_class} p={dec.p_top:.3f} n_eff={dec.n_eff:.2f} reliability={dec.reliability}"
