"""Evidence categorisation and contradiction detection.

Distinguishes three situations that must not be conflated:
  ABSENCE        too little usable evidence (effective evidence count below a floor)
  UNCERTAINTY    evidence exists but does not discriminate (high-entropy belief, no strong evidence either way)
  CONTRADICTION  substantial independent-information weight supports AND opposes the leading hypothesis

All thresholds live in ``ContradictionConfig`` and are *documented defaults* (UNVALIDATED) unless a
development-set procedure produced them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from ..core.config import BaseConfig
from ..core.types import EvidenceRecord
from ..evidence.integrator import SetIntegration


@dataclass(frozen=True)
class ContradictionConfig(BaseConfig):
    support_margin: float = 0.5
    contra_margin: float = 0.5
    weak_margin: float = 0.2
    weak_quality: float = 0.3
    unreliable_quality: float = 0.1
    ood_threshold: float = 3.0
    redundancy_rho: float = 0.9
    contra_weight_frac: float = 0.25
    n_eff_min: float = 0.75
    uncertain_entropy_frac: float = 0.5   # normalised entropy above this => UNCERTAINTY
    top_m: int = 3


@dataclass
class ContradictionReport:
    kind: str                                   # ABSENCE | CONTRADICTION | UNCERTAINTY | CONSISTENT
    leading: int
    competing: List[int]
    supporting: List[str]
    weak: List[str]
    contradictory: List[str]
    unreliable: List[str]
    redundant: List[str]
    missing: List[str]
    support_weight: float
    contra_weight: float
    entropy_norm: float
    per_hypothesis: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    @property
    def contradiction_present(self) -> bool:
        return self.kind == "CONTRADICTION"

    def summary(self) -> Dict[str, Any]:
        return {"kind": self.kind, "leading": self.leading, "competing": self.competing,
                "n_supporting": len(self.supporting), "n_weak": len(self.weak), "n_contradictory": len(self.contradictory),
                "n_unreliable": len(self.unreliable), "n_redundant": len(self.redundant), "missing": self.missing,
                "support_weight": round(self.support_weight, 6), "contra_weight": round(self.contra_weight, 6),
                "entropy_norm": round(self.entropy_norm, 6)}


def analyse(integ: SetIntegration, records_by_id: Dict[str, EvidenceRecord], cfg: ContradictionConfig,
            min_distinct_views: int = 0) -> ContradictionReport:
    C = integ.belief.shape[0]
    p = integ.belief
    order = np.argsort(-p, kind="stable")
    lead = int(order[0])
    ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum())
    ent_norm = ent / np.log(C) if C > 1 else 0.0
    ids = integ.evidence_ids
    K = len(ids)
    sup, weak, con, unrel, red = [], [], [], [], []
    sw = cw = 0.0
    per_h: Dict[int, Dict[str, Any]] = {int(h): {"p": float(p[h]), "supporting": [], "contradicting": []}
                                       for h in order[: cfg.top_m]}
    # redundancy clusters: highest quality (then canonical order) is primary
    redundant_set = set()
    for i in range(K):
        for j in range(K):
            if i != j and integ.rho[i, j] >= cfg.redundancy_rho:
                if (integ.quality[j], -j) > (integ.quality[i], -i):
                    redundant_set.add(i)
    for k, eid in enumerate(ids):
        rec = records_by_id[eid]
        s = integ.scores[k]
        w = max(float(integ.weights[k]), 0.0)
        others = np.delete(s, lead)
        lead_margin = float(s[lead] - others.max()) if C > 1 else 0.0
        top_k = int(np.argmax(s))
        q = float(rec.quality.quality)
        ood = rec.uncertainty.ood_score
        if q < cfg.unreliable_quality or (ood is not None and ood > cfg.ood_threshold):
            unrel.append(eid)
            continue
        if k in redundant_set:
            red.append(eid)
        if q < cfg.weak_quality or abs(lead_margin) < cfg.weak_margin:
            weak.append(eid)
            continue
        if top_k != lead and float(s[top_k] - s[lead]) >= cfg.contra_margin:
            con.append(eid)
            if k not in redundant_set:
                cw += w
            if top_k in per_h:
                per_h[top_k]["contradicting"].append(eid)
            per_h.setdefault(lead, {"p": float(p[lead]), "supporting": [], "contradicting": []})["contradicting"].append(eid)
        elif top_k == lead and lead_margin >= cfg.support_margin:
            sup.append(eid)
            if k not in redundant_set:
                sw += w
            per_h[lead]["supporting"].append(eid)
        else:
            weak.append(eid)
    missing = []
    if integ.n_eff < cfg.n_eff_min:
        missing.append("effective evidence count below floor")
    if min_distinct_views and len({records_by_id[i].meta.sequence_id + str(records_by_id[i].meta.frame_id)
                                   for i in ids}) < min_distinct_views:
        missing.append("too few distinct views")
    tot = sw + cw
    if K == 0 or integ.n_eff < cfg.n_eff_min:
        kind = "ABSENCE"
    elif tot > 0 and cw >= cfg.contra_weight_frac * tot and sw >= cfg.contra_weight_frac * tot:
        kind = "CONTRADICTION"
    elif ent_norm > cfg.uncertain_entropy_frac:
        kind = "UNCERTAINTY"
    else:
        kind = "CONSISTENT"
    return ContradictionReport(kind, lead, [int(h) for h in order[1: cfg.top_m]], sup, weak, con, unrel, red, missing,
                               sw, cw, ent_norm, per_h)
