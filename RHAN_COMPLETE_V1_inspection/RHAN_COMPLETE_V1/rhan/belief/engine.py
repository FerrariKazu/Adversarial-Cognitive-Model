"""Belief state, revision history and decisions (W3 E/F).

``BeliefEngine`` is a *pure function of the ledger*: belief(t) = integrate_set(ledger evidence at t).
It therefore supports exact reconstruction/verification of any past belief, and keeps the
mathematical aggregation of an unordered set separate from the order in which evidence arrived.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.config import BaseConfig
from ..core.provenance import Decision, ReliabilityStatus
from ..core.types import ClassSpace, EvidenceRecord
from ..evidence.dependence import DependenceModel
from ..evidence.integrator import IntegratorConfig, SetIntegration, integrate_set
from ..ledger.ledger import EvidenceLedger
from .contradiction import ContradictionConfig, ContradictionReport, analyse


@dataclass(frozen=True)
class DecisionConfig(BaseConfig):
    tau_accept: float = 0.90
    tau_revise: float = 0.95      # stricter than accept: hysteresis against flip-flopping
    margin_min: float = 1.0       # nats between leading and runner-up belief log-odds
    n_eff_min: float = 1.5
    accept_with_contradiction: bool = False
    threshold_provenance: str = "documented-default-UNVALIDATED"   # or "dev-derived:<partition hash>"
    derived_fields: tuple = ()    # which of the thresholds above were actually derived from data (the rest are defaults)


@dataclass
class BeliefSnapshot:
    index: int
    ledger_count: int
    ledger_head: str
    n_evidence: int
    belief: np.ndarray
    top_class: int
    p_top: float
    log_margin: float
    n_eff: float
    evidence_ids: List[str]
    rule_id: str
    config_hash: str
    belief_hash: str
    reliability: ReliabilityStatus
    contradiction: Dict[str, Any]
    decision: Decision
    decision_reasons: List[str]
    revision: Dict[str, Any]
    accepted_class: Optional[int]


class BeliefEngine:
    def __init__(self, ledger: EvidenceLedger, classes: ClassSpace, dependence: Optional[DependenceModel] = None,
                 integ_cfg: IntegratorConfig = IntegratorConfig(), contra_cfg: ContradictionConfig = ContradictionConfig(),
                 decision_cfg: DecisionConfig = DecisionConfig(), log_prior: Optional[np.ndarray] = None,
                 feature_provider=None):
        self.ledger, self.classes = ledger, classes
        self.dependence = dependence or DependenceModel()
        self.integ_cfg, self.contra_cfg, self.decision_cfg = integ_cfg, contra_cfg, decision_cfg
        self.log_prior = log_prior
        self.feature_provider = feature_provider          # callable(EvidenceRecord)->np.ndarray or None
        self.history: List[BeliefSnapshot] = []
        self.accepted_class: Optional[int] = None

    # ------------------------------------------------------------------ pure computation
    def compute(self, upto: Optional[int] = None):
        recs = self.ledger.evidence_records(upto)
        feats = None
        if self.feature_provider is not None:
            feats = {}
            for r in recs:
                f = self.feature_provider(r)
                if f is not None:
                    feats[r.evidence_id] = f
        integ = integrate_set(recs, self.dependence, self.integ_cfg, n_classes=self.classes.n, log_prior=self.log_prior,
                              features=feats)
        by_id = {r.evidence_id: r for r in recs}
        rep = analyse(integ, by_id, self.contra_cfg)
        return integ, rep

    def reconstruct(self, upto_ledger_count: int) -> SetIntegration:
        return self.compute(upto_ledger_count)[0]

    # ------------------------------------------------------------------ updates
    def ingest(self, record: EvidenceRecord, *, image_bytes=None, image_array=None) -> None:
        """Append one observation to the ledger WITHOUT revising the belief (batch ingestion; call ``revise``/``compute`` afterwards).
        The ledger's provenance check still applies: only OBSERVED evidence is accepted."""
        self.ledger.append_evidence(record, image_bytes=image_bytes, image_array=image_array)

    def add_evidence(self, record: EvidenceRecord, *, image_bytes=None, image_array=None, budget_remaining: int = 0
                     ) -> BeliefSnapshot:
        self.ingest(record, image_bytes=image_bytes, image_array=image_array)
        return self.revise(budget_remaining=budget_remaining)

    def revise(self, budget_remaining: int = 0) -> BeliefSnapshot:
        integ, rep = self.compute()
        prev = self.history[-1] if self.history else None
        revision = self._revision_reason(prev, integ, rep)
        decision, reasons = self._decide(integ, rep, budget_remaining)
        p = integ.belief
        order = np.argsort(-p, kind="stable")
        top = int(order[0])
        lm = float(np.log(max(p[top], 1e-12)) - np.log(max(p[order[1]], 1e-12))) if len(p) > 1 else float("inf")
        if decision in (Decision.ACCEPT, Decision.REVISE):
            self.accepted_class = top
        snap = BeliefSnapshot(len(self.history), len(self.ledger), self.ledger.head, integ.n_unique, p.copy(), top,
                              float(p[top]), lm, integ.n_eff, list(integ.evidence_ids), integ.rule_id, integ.config_hash,
                              integ.belief_hash, integ.reliability, rep.summary(), decision, reasons, revision,
                              self.accepted_class)
        self.history.append(snap)
        self.ledger.append_integration({
            "snapshot": snap.index, "evidence_ids": snap.evidence_ids, "rule_id": snap.rule_id,
            "config_hash": snap.config_hash, "dependence_status": integ.dependence_status, "belief_hash": snap.belief_hash,
            "top_class": top, "p_top": round(float(p[top]), 8), "n_eff": round(float(integ.n_eff), 8),
            "decision": decision.value, "revision_kind": revision["kind"]})
        return snap

    # ------------------------------------------------------------------ explanation
    def _revision_reason(self, prev: Optional[BeliefSnapshot], integ: SetIntegration, rep: ContradictionReport
                         ) -> Dict[str, Any]:
        top = int(np.argmax(integ.belief))
        new_ids = [i for i in integ.evidence_ids if prev is None or i not in set(prev.evidence_ids)]
        merged = {k: v for k, v in integ.merged_duplicates.items()}
        out: Dict[str, Any] = {"new_evidence_ids": new_ids, "merged_duplicates": merged,
                               "excluded": integ.excluded, "n_eff": float(integ.n_eff)}
        if prev is None:
            out["kind"] = "INITIAL"
            out["explanation"] = f"first integration of {len(new_ids)} evidence record(s)"
            return out
        d_n = float(integ.n_eff - prev.n_eff)
        d_p = float(integ.belief[prev.top_class] - prev.belief[prev.top_class])
        out["delta_n_eff"], out["delta_p_prev_top"] = d_n, d_p
        if not new_ids:
            out["kind"] = "NO_NEW_INFORMATION"
            out["explanation"] = "added records were exact duplicates or excluded; belief unchanged"
        elif top != prev.top_class:
            out["kind"] = "REVERSAL"
            out["contradictory_ids"] = rep.contradictory
            out["explanation"] = (f"leading hypothesis changed {prev.top_class}->{top} after {len(new_ids)} new record(s); "
                                  f"contradictory evidence: {len(rep.contradictory)} record(s)")
        elif d_p > 1e-9:
            out["kind"] = "SUPPORT"
            out["explanation"] = f"leading hypothesis {top} strengthened (+{d_p:.4f}), effective evidence {d_n:+.3f}"
        elif d_p < -1e-9:
            out["kind"] = "WEAKENED"
            out["explanation"] = f"leading hypothesis {top} weakened ({d_p:.4f}) by new evidence"
        else:
            out["kind"] = "NEUTRAL"
            out["explanation"] = "new evidence did not move belief"
        if rep.kind == "CONTRADICTION":
            out["explanation"] += "; contradiction flagged"
        return out

    # ------------------------------------------------------------------ decisions
    def _decide(self, integ: SetIntegration, rep: ContradictionReport, budget: int):
        c = self.decision_cfg
        p = integ.belief
        order = np.argsort(-p, kind="stable")
        top = int(order[0])
        ptop = float(p[top])
        lm = float(np.log(max(p[top], 1e-12)) - np.log(max(p[order[1]], 1e-12))) if len(p) > 1 else float("inf")
        reasons: List[str] = []
        if rep.kind == "ABSENCE":
            return (Decision.REQUEST_EVIDENCE if budget > 0 else Decision.ABSTAIN,
                    ["insufficient usable evidence" + ("" if budget > 0 else "; no budget left")])
        blocked = []
        if rep.kind == "CONTRADICTION" and not c.accept_with_contradiction:
            blocked.append("unresolved contradiction")
        if integ.n_eff < c.n_eff_min:
            blocked.append(f"n_eff {integ.n_eff:.2f} < {c.n_eff_min}")
        if lm < c.margin_min:
            blocked.append(f"log-margin {lm:.2f} < {c.margin_min}")
        if self.accepted_class is not None and top != self.accepted_class:
            need = c.tau_revise
            if ptop >= need and not blocked:
                return Decision.REVISE, [f"p={ptop:.3f} >= tau_revise {need}; previous conclusion {self.accepted_class} revised"]
            blocked.append(f"p {ptop:.3f} < tau_revise {need} for revising the previous conclusion")
        elif ptop >= c.tau_accept and not blocked:
            if self.accepted_class == top:
                return Decision.RETAIN, [f"conclusion {top} still supported (p={ptop:.3f})"]
            return Decision.ACCEPT, [f"p={ptop:.3f} >= tau_accept {c.tau_accept}"]
        else:
            if ptop < c.tau_accept:
                blocked.append(f"p {ptop:.3f} < tau_accept {c.tau_accept}")
        if self.accepted_class is not None and top == self.accepted_class and blocked:
            reasons = ["previous conclusion retained provisionally, but: " + "; ".join(blocked)]
        else:
            reasons = blocked
        if budget > 0:
            return Decision.REQUEST_EVIDENCE, reasons
        return Decision.ABSTAIN, reasons + ["observation budget exhausted"]

    # ------------------------------------------------------------------ verification
    def verify_history(self) -> bool:
        """Recompute every historical belief from its ledger prefix and compare bit-for-bit (via hash)."""
        for s in self.history:
            if self.reconstruct(s.ledger_count).belief_hash != s.belief_hash:
                return False
        return True
