"""Guarded controller: primary proposer + validator + mandatory deterministic fallback + circuit breaker + tamper-evident audit log."""
from __future__ import annotations

from typing import Any, Optional

from ..core.errors import ProposalParseError
from ..ledger.events import EventLog
from .deterministic import DeterministicController
from .types import ControllerDecision, ControllerInput, Proposal
from .validator import ProposalValidator


class GuardedController:
    def __init__(self, primary: Optional[Any] = None, fallback: Optional[DeterministicController] = None,
                 validator: Optional[ProposalValidator] = None, log: Optional[EventLog] = None, max_consecutive_failures: int = 3):
        self.primary, self.fallback = primary, fallback or DeterministicController()
        self.validator, self.log = validator or ProposalValidator(), log
        self.max_failures = max_consecutive_failures
        self.reset()

    def reset(self) -> None:
        self.consecutive_failures = 0
        self.circuit_open = False

    def decide(self, inp: ControllerInput) -> ControllerDecision:
        primary_p: Optional[Proposal] = None
        reason = ""
        if self.primary is None:
            reason = "no-primary"
        elif self.circuit_open:
            reason = "circuit-open"
        else:
            try:
                primary_p = self.primary.propose(inp)
            except ProposalParseError as e:
                reason = f"parse-error: {e}"
            except TimeoutError:
                reason = "timeout"
            except Exception as e:  # noqa: BLE001  (any model failure must degrade to the fallback, never propagate)
                reason = f"model-error: {type(e).__name__}"
            if primary_p is not None:
                v = self.validator.check(primary_p, inp)
                if not v.ok:
                    reason = f"invalid: {v.reason}"
                elif primary_p.kind == "none":
                    reason = "primary-abstained"
                else:
                    reason = ""
            if reason:
                if not reason.startswith("primary-abstained"):
                    self.consecutive_failures += 1
                    if self.consecutive_failures >= self.max_failures:
                        self.circuit_open = True
            else:
                self.consecutive_failures = 0
        if self.primary is not None and not reason:
            chosen, used, fail_closed = primary_p, False, False
        else:
            fb = self.fallback.propose(inp)
            ok = self.validator.check(fb, inp).ok
            chosen, used, fail_closed = (fb, True, False) if ok else (Proposal("none", None, "fallback invalid: fail closed", None, "guard"), True, True)
        d = ControllerDecision(chosen, used, reason, primary_p, inp.content_hash(), fail_closed)
        if self.log is not None:
            b, bud = inp.belief, inp.budget
            state = {"decision": b.decision, "n_eff": round(b.n_eff, 6), "step": bud.step, "remaining_cost": round(bud.remaining_cost, 6),
                     "remaining_steps": bud.remaining_steps, "n_candidates": len(inp.candidates),
                     "top_class": b.top[0][0] if b.top else None, "p_top": round(b.top[0][1], 6) if b.top else None}
            self.log.append_event("controller_decision", {"state": state, "prompt_version": getattr(self.primary, "prompt_version", None),
                "input_hash": d.input_hash, "episode": inp.episode_key[:48], "chosen": {"kind": chosen.kind, "target": chosen.target, "source": chosen.source},
                "primary": None if primary_p is None else {"kind": primary_p.kind, "target": primary_p.target, "source": primary_p.source,
                                                           "trace": dict(primary_p.trace)},
                "fallback_used": used, "reason": reason, "fail_closed": fail_closed, "circuit_open": self.circuit_open})
        return d
