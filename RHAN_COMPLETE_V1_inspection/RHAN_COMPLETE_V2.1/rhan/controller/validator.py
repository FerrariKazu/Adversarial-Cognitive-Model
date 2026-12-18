"""Safety validation of proposals against the typed input.

The validator guarantees a proposal is (1) well-formed, (2) among the actions that were offered, (3) affordable, (4) not a premature stop.
It checks SAFETY, not QUALITY: a valid-but-poor proposal passes.  Quality is established separately, by a preregistered paired
non-inferiority comparison against the deterministic controller (gate W6, ``SCIENTIFIC_GATES.md``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .types import ALLOWED_KINDS, MAX_RATIONALE, ControllerInput, Proposal


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str = ""


class ProposalValidator:
    def check(self, p: Proposal, inp: ControllerInput) -> ValidationResult:
        if p.kind not in ALLOWED_KINDS:
            return ValidationResult(False, f"unknown kind {p.kind!r}")
        if p.kind != "none" and p.kind not in inp.capabilities:
            return ValidationResult(False, f"kind {p.kind!r} not offered (capabilities {inp.capabilities})")
        if len(p.rationale) > MAX_RATIONALE:
            return ValidationResult(False, "rationale too long")
        if p.confidence is not None and not (isinstance(p.confidence, (int, float)) and math.isfinite(p.confidence) and 0.0 <= p.confidence <= 1.0):
            return ValidationResult(False, "confidence must be a finite number in [0,1]")
        b = inp.budget
        afford = [c for c in inp.candidates if c.cost <= b.remaining_cost + 1e-9] if b.remaining_steps > 0 else []
        if p.kind == "observe":
            if isinstance(p.target, bool) or not isinstance(p.target, int):
                return ValidationResult(False, "observe needs an integer candidate id")
            if p.target not in {c.cid for c in afford}:
                return ValidationResult(False, f"candidate {p.target} is not an affordable offered candidate")
        elif p.kind == "stop":
            exp_ok = "run_experiment" in inp.capabilities and any(e.cost <= b.remaining_cost + 1e-9 for e in inp.experiments)
            if inp.belief.decision != "ACCEPT" and (afford or exp_ok):
                return ValidationResult(False, "premature stop: belief not accepted and affordable actions remain")
            if p.target is not None:
                return ValidationResult(False, "stop takes no target")
        elif p.kind == "run_experiment":
            if not isinstance(p.target, str) or p.target not in {e.eid for e in inp.experiments}:
                return ValidationResult(False, "experiment id not offered")
            e = next(e for e in inp.experiments if e.eid == p.target)
            if e.cost > b.remaining_cost + 1e-9:
                return ValidationResult(False, "experiment not affordable")
        else:                                                    # "none"
            if p.target is not None:
                return ValidationResult(False, "none takes no target")
        return ValidationResult(True)
