"""Fast expected-entropy computation for candidate views, exactly consistent with the W3 integrator.

The integrator's pooled score is ``E = sum_k a_k S_k`` with weights ``a = Sigma^-1 1`` that depend on the records' quality / camera /
time covariates but NOT on the records' scores (features are not supplied for a hypothetical record).  So for each candidate the
weights are computed once through ``integrate_set`` (one template record), and every sampled outcome only needs ``E_real + a_j s``.
``belief_for`` reproduces ``rollout.what_if_belief`` to numerical precision (tested).

The expectation is over y ~ current belief and a view score vector drawn from the observation model given (y, visibility).  It is
MODEL-BASED (the belief is an unvalidated pooling output), not a Bayesian information gain.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

from ..core.seed import derive_seed
from ..evidence import DependenceModel, IntegratorConfig, integrate_set
from ..reliability.metrics import entropy
from ..world_model.rollout import hypothetical_score_record
from .obsmodel import ClassConditionalObsModel, centred_log_softmax
from .types import CandidateInfo, PolicyView


def _ent(p: np.ndarray) -> np.ndarray:
    return entropy(np.atleast_2d(p))


class GainEstimator:
    def __init__(self, view: PolicyView, dependence: DependenceModel, cfg: IntegratorConfig, obs: ClassConditionalObsModel,
                 n_samples: int = 32, seed: int = 0):
        self.view, self.dep, self.obs, self.n = view, dependence, obs, n_samples
        # the what-if integration admits exactly the view's evidence provenance plus the PREDICTED what-if record
        self.cfg = dataclasses.replace(cfg, allowed_provenance=tuple(sorted({view.provenance, "PREDICTED"})))
        self.C = view.n_classes
        rng = np.random.default_rng(derive_seed("w5-gain", seed, view.episode_key, view.step))
        p = np.clip(view.belief, 1e-12, 1)
        self.y = rng.choice(self.C, size=n_samples, p=p / p.sum())      # common random numbers across candidates
        self.u = rng.random(n_samples)
        self.q_mean = float(np.clip(np.mean(view.hist_quality), self.cfg.q_min, 1.0)) if len(view.hist_quality) else 0.75
        self.H0 = float(_ent(view.belief)[0])
        self.log_prior = np.full(self.C, -np.log(self.C))

    def _template(self, cand: CandidateInfo, tag: str = "t"):
        v = self.view
        rec = hypothetical_score_record(np.zeros(self.C), v.label_space_id, "gain-template", v.records[0].meta.sequence_id if v.records else "ep",
                                        cand.frame_id, cand.camera, self.q_mean, v.records[0].object_id if v.records else None,
                                        digest=f"w5-template|{v.episode_key}|{v.step}|{cand.cid}|{tag}")
        integ = integrate_set(list(v.records) + [rec], self.dep, self.cfg, n_classes=self.C)
        ids = integ.evidence_ids
        jid = rec.canonical().evidence_id
        if jid not in ids:                                   # excluded (quality) or merged: the candidate cannot change the belief
            return None
        j = ids.index(jid)
        return float(integ.weights[j]), integ.weights @ integ.scores        # a_j, E_real (S_j = 0 for the template)

    def belief_for(self, cand: CandidateInfo, logits: np.ndarray) -> np.ndarray:
        """Belief after adding a hypothetical view with these logits (identical to ``what_if_belief`` on the same record)."""
        t = self._template(cand)
        if t is None:
            return self.view.belief
        a_j, E_real = t
        s = centred_log_softmax(logits)
        z = self.log_prior + self.cfg.beta * (E_real + a_j * s)
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def expected_entropy(self, cand: CandidateInfo, vis: Optional[float] = None) -> float:
        t = self._template(cand)
        if t is None:
            return self.H0
        a_j, E_real = t
        S = self.obs.sample(self.y, vis, self.u)                           # (n,C) centred log-scores
        z = self.log_prior[None] + self.cfg.beta * (E_real[None] + a_j * S)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return float(_ent(p).mean())

    def gain(self, cand: CandidateInfo, vis: Optional[float] = None) -> float:
        return self.H0 - self.expected_entropy(cand, vis)
