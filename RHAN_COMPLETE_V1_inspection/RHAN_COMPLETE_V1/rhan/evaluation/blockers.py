"""The open blockers (BLOCKERS.md) as data, so gates, the preflight check and the readiness table all read ONE list.

A blocker is something only the user, the data owner or real hardware can resolve.  ``evaluate_gate`` refuses a final-test verdict while a
blocker listed in the gate's ``requires`` is open.  Nothing in the code resolves a blocker: the person who resolved it says so explicitly
(``--resolved B-003`` on the command line), and the report records that declaration.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

from ..core.errors import ConfigError

BLOCKERS: Dict[str, str] = {
    "B-001": "Stage 0B closeout, Stage 1 documents and the Stage 1B interface specification are not available to this workspace",
    "B-002": "no GPU in the build sandbox: GPU code paths (fp16 AMP, DDP over NCCL, per-GPU memory monitor) are CPU/gloo-tested only",
    "B-003": "the real CO3D v2 layout was implemented from public documentation and never run against a real download",
    "B-004": "CO3D dataset-specific terms have not been read (only the codebase licence is known)",
    "B-005": "the DINOv2 weights file SHA-256 has not been recorded or compared with the Stage 0A manifest",
    "B-006": "no action-labelled real-world data has been selected or licensed for the action-conditioned world model",
    "B-007": "DINOv3 licence and dataset-overlap review (adapter slot only, no loader)",
    "B-008": "V-JEPA 2.1 weights licence and compute review (adapter slot only, no loader)",
    "B-009": "Stage 1B conformance cannot be tested: the interface specification and fixtures are unavailable (consequence of B-001)",
    "B-010": "no open reasoning model has been loaded or evaluated for the controller",
    "B-011": "the causal experimental engine has only been exercised on simulated closed-space systems",
}


def open_blockers(resolved: Iterable[str] = ()) -> Tuple[str, ...]:
    """All blockers except those the user explicitly declared resolved.  An unknown id is an error (a typo must not silently open a gate)."""
    res = {str(r).strip() for r in resolved if str(r).strip()}
    unknown = res - set(BLOCKERS)
    if unknown:
        raise ConfigError(f"unknown blocker id(s) {sorted(unknown)}; known: {sorted(BLOCKERS)}")
    return tuple(b for b in sorted(BLOCKERS) if b not in res)
