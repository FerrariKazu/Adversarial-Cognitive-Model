"""Deterministic controller — the mandatory fallback.  Pure function of the typed input; no randomness, no model, no I/O.

Rules, in order: (1) belief already ACCEPTable -> stop; (2) nothing affordable -> stop; (3) if experiments are offered and the best
experiment's expected gain per cost is at least the best candidate's -> run it; (4) otherwise observe the candidate with the highest gain per
cost (or, if gains were not supplied, novelty per cost).  Ties go to the lowest id.  Property-tested: its output always passes the validator.
"""
from __future__ import annotations


from .types import ControllerInput, Proposal


class DeterministicController:
    name = "deterministic-v1"

    def propose(self, inp: ControllerInput) -> Proposal:
        b = inp.budget
        afford = [c for c in inp.candidates if c.cost <= b.remaining_cost + 1e-9] if b.remaining_steps > 0 else []
        exps = [e for e in inp.experiments if e.cost <= b.remaining_cost + 1e-9 and "run_experiment" in inp.capabilities]
        if inp.belief.decision == "ACCEPT":
            return Proposal("stop", None, "belief meets the acceptance rule", None, self.name)
        if not afford and not exps:
            return Proposal("stop", None, "no affordable action remains", None, self.name)
        best_c = None
        if afford:
            have_gain = all(c.gain_per_cost is not None for c in afford)
            key = (lambda c: c.gain_per_cost) if have_gain else (lambda c: c.novelty / max(c.cost, 1e-9))
            best_c = max(afford, key=lambda c: (key(c), -c.cid))
            best_c_val = float(key(best_c))
        best_e = None
        if exps and all(e.expected_gain is not None for e in exps):
            best_e = max(exps, key=lambda e: (e.expected_gain / max(e.cost, 1e-9), tuple(-ord(ch) for ch in e.eid)))
        if best_e is not None and (best_c is None or best_e.expected_gain / max(best_e.cost, 1e-9) >= best_c_val):
            return Proposal("run_experiment", best_e.eid, f"experiment {best_e.eid}: highest expected gain per cost", None, self.name)
        if best_c is None:
            return Proposal("stop", None, "only experiments with unknown gain remain", None, self.name) if not exps else \
                Proposal("run_experiment", sorted(exps, key=lambda e: e.eid)[0].eid, "first affordable experiment", None, self.name)
        return Proposal("observe", best_c.cid, f"candidate {best_c.cid}: highest expected gain per cost", None, self.name)
