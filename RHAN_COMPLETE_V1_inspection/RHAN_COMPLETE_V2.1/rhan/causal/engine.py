"""W7 Causal Experimental Engine: plan -> (approve) -> execute -> record -> update -> conclude, with a tamper-evident audit log.

Authority and scope (enforced in code, tested):
* The engine reasons inside a CLOSED, finite hypothesis space.  Its conclusions are statements about that space ("hypothesis h has posterior
  p, supported by interventional data"), never general causal-discovery claims; every ``CausalClaim`` carries that scope text.
* Only experiment OUTCOMES update the posterior, and an outcome must come from an executor (SIMULATED sandbox, or OBSERVED real system).
  PREDICTED (world model) and INFERRED (controller proposal) records are refused: a forecast of what an experiment would show is not data.
* ``Experiment.regime`` is derived from ``do`` (observational vs interventional) and is the only route to the likelihood: observational
  data cannot be relabelled as interventional.
* An executor on a real system (provenance OBSERVED) is never run without an explicit, logged human approval AND a log constructed to admit
  OBSERVED outcomes.  The only executor shipped is a SIMULATED sandbox; the real-world executor is an interface stub.
* The log is an ``EventLog`` (hash-chained, can never hold evidence records).  It stores the hypothesis space, prior, rule, every plan, approval,
  outcome (with seed and executor id) and posterior update, so a run can be replayed and a claim re-derived from it.
* The conclusion thresholds are documented DEFAULTS (``status = UNVALIDATED_DEFAULTS``), not derived values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import BudgetExceeded, ConfigError, ApprovalRequired, IntegrityError, ProvenanceError
from ..core.hashing import sha256_obj
from ..core.provenance import Provenance, ReliabilityStatus
from ..core.seed import derive_seed
from ..ledger.events import EventLog
from .experiments import Experiment, ExecutorInterface, Outcome
from .inference import (EIG_FLOOR, TV_EPS, Accumulated, check_space, expected_information_gain, gof_pvalue, loglik_kernel, posterior_from,
                        prob_matrix, separation_matrix, space_digest)
from .scm import SCM

CEE_FORMAT = "rhan-cee/1"
CLAIM_SCOPE = ("Statement about a CLOSED, user-specified hypothesis space under the stated prior; model-based; not a general causal-discovery "
               "claim; the reliability of the conclusion thresholds is UNVALIDATED.")


# ------------------------------------------------------------------------------------------------------------------ config types
@dataclass(frozen=True)
class Budget:
    max_cost: float = math.inf
    max_experiments: int = 10 ** 9


@dataclass(frozen=True)
class ConclusionRule:
    """Documented defaults for labelling a conclusion.  NOT derived or validated: ``status`` says so and travels with every conclusion."""
    tau: float = 0.95            # posterior needed to call a hypothesis "identified"
    bf_min: float = 10.0         # DATA must favour the top hypothesis over EVERY competitor by this Bayes factor (guards against prior-driven calls)
    alpha_gof: float = 0.01      # out-of-space test level
    n_boot: int = 400            # Monte-Carlo size of the goodness-of-fit test
    max_enum: int = 200_000      # largest exact EIG enumeration; above it a fixed-seed Monte-Carlo estimate is used (and reported)
    n_mc: int = 20_000
    status: str = "UNVALIDATED_DEFAULTS"

    def __post_init__(self):
        if not (0.5 < self.tau < 1.0) or self.bf_min < 1.0 or not (0.0 < self.alpha_gof < 1.0) or self.n_boot < 50:
            raise ConfigError(f"invalid ConclusionRule {self}")


@dataclass(frozen=True)
class Approval:
    approved: bool
    approver_id: str
    note: str = ""


Approver = Callable[[Experiment, Dict[str, Any]], Approval]


@dataclass(frozen=True)
class PlanEntry:
    experiment: Experiment
    eig: float                               # nats
    cost: float
    eig_per_cost: float
    method: str                              # "exact" | "mc"
    informative: bool                        # EIG >= EIG_FLOOR
    separates: Tuple[Tuple[str, str], ...]   # pairs of still-plausible hypotheses whose predictions differ under this experiment
    affordable: bool

    def to_dict(self) -> Dict[str, Any]:
        e = self.experiment
        return {"eid": e.eid, "do": [list(x) for x in e.do], "regime": e.regime, "n": e.n, "cost": e.cost, "eig": round(self.eig, 10),
                "eig_per_cost": round(self.eig_per_cost, 10), "method": self.method, "informative": self.informative,
                "separates": [list(p) for p in self.separates], "affordable": self.affordable}


@dataclass(frozen=True)
class CausalClaim:
    claim_id: str
    hypothesis: str
    edges: Tuple[Tuple[str, str], ...]
    latent: Tuple[str, ...]
    posterior: float
    support_regime: str                      # "interventional" | "observational" | "mixed" | "none": which data separated it from its closest competitor
    log_bayes_factor: Dict[str, Dict[str, float]]   # competitor -> {"observational": x, "interventional": y} (natural log)
    n_outcomes: int
    outcome_digests: Tuple[str, ...]
    executor_provenance: Tuple[str, ...]     # provenance of every outcome used (SIMULATED unless a real executor was approved)
    space: str                               # space digest (hypotheses + prior)
    statement: str
    scope: str = CLAIM_SCOPE
    provenance: Provenance = Provenance.INFERRED
    reliability: ReliabilityStatus = ReliabilityStatus.UNVALIDATED

    @property
    def about_real_world(self) -> bool:
        """True only if every supporting outcome came from an approved real-system executor.  Even then reliability stays UNVALIDATED."""
        return bool(self.executor_provenance) and all(p == Provenance.OBSERVED.value for p in self.executor_provenance)

    def to_dict(self) -> Dict[str, Any]:
        return {"claim_id": self.claim_id, "hypothesis": self.hypothesis, "edges": [list(e) for e in self.edges], "latent": list(self.latent),
                "posterior": self.posterior, "support_regime": self.support_regime, "log_bayes_factor": self.log_bayes_factor,
                "n_outcomes": self.n_outcomes, "outcome_digests": list(self.outcome_digests), "executor_provenance": list(self.executor_provenance),
                "space": self.space, "statement": self.statement, "scope": self.scope, "provenance": self.provenance.value,
                "reliability": self.reliability.value}


@dataclass(frozen=True)
class Conclusion:
    kind: str                                # identified | unresolved | prior_dominated | out_of_space
    top: str
    posterior: Tuple[Tuple[str, float], ...]
    credible_set: Tuple[str, ...]
    gof_p: Optional[float]
    n_observational: int
    n_interventional: int
    min_log_bf: Optional[float]              # smallest data-only log Bayes factor of the top hypothesis over a competitor
    reason: str
    rule: ConclusionRule
    claims: Tuple[CausalClaim, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "top": self.top, "posterior": [[h, p] for h, p in self.posterior], "credible_set": list(self.credible_set),
                "gof_p": self.gof_p, "n_observational": self.n_observational, "n_interventional": self.n_interventional,
                "min_log_bf": self.min_log_bf, "reason": self.reason, "rule": self.rule.__dict__,
                "claim_ids": [c.claim_id for c in self.claims]}


# ------------------------------------------------------------------------------------------------------------------ audit log
class CausalLog(EventLog):
    """Hash-chained causal audit trail.  Refuses PREDICTED/INFERRED outcomes always, and OBSERVED outcomes unless ``admit_observed``."""

    def __init__(self, path=None, log_id: str = "cee", auth_key: Optional[bytes] = None, anchor_path=None, admit_observed: bool = False):
        self.admit_observed = admit_observed
        super().__init__(path=path, log_id=log_id, auth_key=auth_key, anchor_path=anchor_path)

    def admitted(self) -> Tuple[Provenance, ...]:
        return (Provenance.SIMULATED,) + ((Provenance.OBSERVED,) if self.admit_observed else ())

    def append_outcome(self, o: Outcome, cost: float) -> Dict[str, Any]:
        if o.provenance not in self.admitted():
            raise ProvenanceError(f"causal log admits {[p.value for p in self.admitted()]} outcomes; refusing {o.provenance.value}")
        return self.append_event("cee_outcome", {"index": o.index, "eid": o.eid, "do": [list(x) for x in o.do], "regime": o.regime, "n": o.n,
                                                 "counts": list(o.counts), "provenance": o.provenance.value, "executor_id": o.executor_id,
                                                 "seed": o.seed, "cost": cost, "outcome_digest": o.digest()})

    def outcome_records(self) -> List[Dict[str, Any]]:
        return self.events("cee_outcome")


def _outcome_from_event(e: Mapping[str, Any]) -> Outcome:
    return Outcome(e["eid"], tuple((str(k), int(v)) for k, v in e["do"]), int(e["n"]), tuple(int(c) for c in e["counts"]),
                   Provenance(e["provenance"]), e["executor_id"], int(e["seed"]), int(e["index"]))


def _edges(s: SCM) -> Tuple[Tuple[Tuple[str, str], ...], Tuple[str, ...]]:
    return (tuple((p, v.name) for v in s.vars for p in v.parents), tuple(v.name for v in s.vars if v.latent))


# ------------------------------------------------------------------------------------------------------------------ engine
Chooser = Callable[["CEEEngine", List[PlanEntry]], Optional[Experiment]]


class CEEEngine:
    def __init__(self, hypotheses: Sequence[SCM], executor: Optional[ExecutorInterface] = None, prior: Optional[Sequence[float]] = None,
                 log: Optional[CausalLog] = None, budget: Budget = Budget(), rule: ConclusionRule = ConclusionRule(), seed: int = 0,
                 coverage_first: bool = False):
        self.scms: Tuple[SCM, ...] = tuple(hypotheses)
        self.observed, self.m = check_space(self.scms)
        K = len(self.scms)
        pr = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)
        if pr.shape != (K,) or np.any(pr <= 0) or abs(pr.sum() - 1.0) > 1e-9:
            raise ConfigError("prior must be strictly positive (Cromwell's rule) and sum to 1")
        self.prior = pr
        self.log_prior = np.log(pr)
        self.executor, self.budget, self.rule, self.seed = executor, budget, rule, seed
        self.coverage_first = bool(coverage_first)
        self.digest = space_digest(self.scms, pr)
        if executor is not None:
            ex_obs = executor.observed() if hasattr(executor, "observed") else None
            if ex_obs is not None and tuple(ex_obs) != self.observed:
                raise ConfigError(f"executor observes {tuple(ex_obs)}, hypotheses are over {self.observed}")
        self.log = log if log is not None else CausalLog(log_id=f"cee:{self.digest}")
        self.outcomes: List[Outcome] = []
        self._costs: List[float] = []
        self.acc = Accumulated(np.zeros(K), np.zeros(K), np.zeros(K))
        self.posterior: Optional[np.ndarray] = self.prior.copy()
        self.spent = 0.0
        if len(self.log) == 0:
            self._append_header()
        else:
            self._restore()

    # ------------------------------------------------------------------ properties
    @property
    def exhausted(self) -> bool:
        return self.posterior is None

    def remaining(self) -> Tuple[float, int]:
        return (self.budget.max_cost - self.spent, self.budget.max_experiments - len(self.outcomes))

    def posterior_dict(self) -> Dict[str, float]:
        return {} if self.posterior is None else {s.hid: float(p) for s, p in zip(self.scms, self.posterior)}

    # ------------------------------------------------------------------ log header / restore
    def _header(self) -> Dict[str, Any]:
        hyps = []
        for s in self.scms:
            edges, latent = _edges(s)
            hyps.append({"hid": s.hid, "digest": s.digest(), "description": s.description, "edges": [list(e) for e in edges], "latent": list(latent)})
        return {"format": CEE_FORMAT, "space_digest": self.digest, "observed": list(self.observed), "hypotheses": hyps,
                "prior": [round(float(p), 12) for p in self.prior], "rule": self.rule.__dict__,
                "budget": {"max_cost": None if math.isinf(self.budget.max_cost) else self.budget.max_cost, "max_experiments": self.budget.max_experiments},
                "executor": None if self.executor is None else {"id": self.executor.id, "provenance": self.executor.provenance.value},
                "admit_observed": self.log.admit_observed}

    def _append_header(self) -> None:
        self.log.append_event("cee_header", self._header())

    def _restore(self) -> None:
        """Rebuild the state from an existing log by replaying its outcomes; refuses a log that does not belong to this space or whose
        recorded posteriors do not follow from its recorded outcomes."""
        self.log.verify().raise_if_bad()
        ev = self.log.events()
        if not ev or ev[0].get("event") != "cee_header" or ev[0].get("format") != CEE_FORMAT:
            raise IntegrityError("not a causal-engine log (missing/unknown header)")
        h = ev[0]
        if h["space_digest"] != self.digest:
            raise IntegrityError("the hypothesis space or prior differs from the one this log was written with; start a new log "
                                 "(replay the old outcomes into the new space with CEEEngine.ingest if that is intended)")
        if h["rule"] != self.rule.__dict__:
            raise ConfigError("the conclusion rule differs from the one in the log header")
        pending: Optional[Outcome] = None
        for e in ev[1:]:
            kind = e.get("event")
            if kind == "cee_outcome":
                o = _outcome_from_event(e)
                if o.digest() != e["outcome_digest"]:
                    raise IntegrityError(f"outcome {e['index']} does not match its recorded digest")
                if o.index != len(self.outcomes):
                    raise IntegrityError(f"outcome index gap at {o.index}")
                if o.provenance not in self.log.admitted():
                    raise ProvenanceError(f"logged outcome {o.index} has provenance {o.provenance.value} not admitted by this log")
                self._apply(o, float(e["cost"]))
                pending = o
            elif kind == "cee_update" and pending is not None:
                logged = e["posterior"]
                now = None if self.posterior is None else self.posterior
                if (logged is None) != (now is None) or (now is not None and not np.allclose(np.asarray(logged, float), now, atol=5e-8)):
                    raise IntegrityError(f"logged posterior after outcome {e['index']} does not follow from the logged outcomes")
                pending = None

    # ------------------------------------------------------------------ state update
    def _apply(self, o: Outcome, cost: float) -> None:
        inc = loglik_kernel(prob_matrix(self.scms, dict(o.do)), o.counts)
        z = np.zeros_like(inc)
        self.acc = Accumulated(self.acc.ll_all + inc, self.acc.ll_obs + (inc if not o.do else z), self.acc.ll_int + (inc if o.do else z))
        self.outcomes.append(o)
        self._costs.append(cost)
        self.spent += cost
        self.posterior = posterior_from(self.log_prior, self.acc)

    def _record(self, o: Outcome, cost: float) -> None:
        self.log.append_outcome(o, cost)
        self._apply(o, cost)
        self.log.append_event("cee_update", {"index": o.index, "regime": o.regime,
                                             "posterior": None if self.posterior is None else [float(p) for p in self.posterior],
                                             "exhausted": self.posterior is None})

    def ingest(self, outcome: Outcome, cost: float = 1.0) -> None:
        """Add an outcome obtained elsewhere (e.g. replaying an older log into a new space).  Same admission rules as ``execute``."""
        if outcome.index != len(self.outcomes):
            raise ConfigError(f"outcome index {outcome.index} != next index {len(self.outcomes)}")
        self._check_outcome_shape(outcome, outcome.eid, outcome.do, outcome.n)
        self._record(outcome, cost)

    # ------------------------------------------------------------------ planning
    def _validate_candidates(self, candidates: Sequence[Experiment]) -> None:
        eids = [e.eid for e in candidates]
        if len(set(eids)) != len(eids):
            raise ConfigError(f"duplicate experiment ids: {eids}")
        for e in candidates:
            self.scms[0].dist(e.do_dict())                     # raises ConfigError for latent/unknown/out-of-range targets
            for s in self.scms[1:]:
                s.dist(e.do_dict())

    def _affordable(self, e: Experiment) -> bool:
        c, k = self.remaining()
        return e.cost <= c + 1e-9 and k > 0

    def plan(self, candidates: Sequence[Experiment]) -> List[PlanEntry]:
        """Rank candidates by expected information gain per unit cost under the current posterior (pure: nothing is logged or run)."""
        self._validate_candidates(candidates)
        if self.exhausted:
            return []
        active = [i for i, p in enumerate(self.posterior) if p > 1e-6]
        out = []
        for e in candidates:
            r = expected_information_gain(self.scms, self.posterior, e, self.rule.max_enum, self.rule.n_mc,
                                          seed=derive_seed("cee-eig", self.digest, e.eid, len(self.outcomes), self.seed))
            tv = separation_matrix(self.scms, e.do_dict())
            seps = tuple((self.scms[a].hid, self.scms[b].hid) for ai, a in enumerate(active) for b in active[ai + 1:] if tv[a, b] > TV_EPS)
            out.append(PlanEntry(e, r.eig, e.cost, r.eig / e.cost, r.method, r.eig >= EIG_FLOOR, seps, self._affordable(e)))
        out.sort(key=lambda p: (not p.affordable, -round(p.eig_per_cost, 10), p.cost, p.experiment.eid))
        return out

    @staticmethod
    def best(entries: Sequence[PlanEntry]) -> Optional[PlanEntry]:
        for p in entries:
            if p.affordable and p.informative:
                return p
        return None

    def propose(self, candidates: Sequence[Experiment]) -> Optional[PlanEntry]:
        """The planner's choice (None if nothing affordable can still separate the plausible hypotheses).  Logs the ranking it used."""
        entries = self.plan(candidates)
        best = self.best(entries)
        self.log.append_event("cee_plan", {"step": len(self.outcomes), "rule": "max EIG per cost among affordable informative candidates",
                                           "posterior_before": [float(p) for p in self.posterior] if self.posterior is not None else None,
                                           "candidates": [p.to_dict() for p in entries], "chosen": None if best is None else best.experiment.eid})
        return best

    # ------------------------------------------------------------------ execution
    def _check_outcome_shape(self, o: Outcome, eid: str, do: Tuple[Tuple[str, int], ...], n: int) -> None:
        if o.eid != eid or tuple(o.do) != tuple(do) or o.n != n:
            raise IntegrityError("outcome does not match the experiment that was requested")
        if len(o.counts) != self.m or any(int(c) != c or c < 0 for c in o.counts) or sum(o.counts) != o.n:
            raise IntegrityError(f"outcome counts must be {self.m} non-negative integers summing to n={o.n}")
        if o.provenance not in (Provenance.SIMULATED, Provenance.OBSERVED):
            raise ProvenanceError(f"only SIMULATED or OBSERVED outcomes can update the posterior, not {o.provenance.value}")
        if o.provenance not in self.log.admitted():
            raise ProvenanceError(f"this log does not admit {o.provenance.value} outcomes")

    def execute(self, experiment: Experiment, approver: Optional[Approver] = None) -> Outcome:
        if self.executor is None:
            raise ConfigError("this engine has no executor")
        if self.exhausted:
            raise ConfigError("every hypothesis has been refuted: the space is exhausted, further experiments cannot update it")
        self._validate_candidates([experiment])
        c, k = self.remaining()
        if experiment.cost > c + 1e-9 or k <= 0:
            raise BudgetExceeded(f"experiment {experiment.eid!r} (cost {experiment.cost}) exceeds the remaining budget ({c}, {k} experiments)")
        if self.executor.provenance == Provenance.OBSERVED:
            if not self.log.admit_observed:
                raise ProvenanceError("an OBSERVED (real-system) executor needs a log constructed with admit_observed=True")
            ap = approver(experiment, {"posterior": self.posterior_dict(), "cost": experiment.cost, "executor": self.executor.id}) if approver else None
            self.log.append_event("cee_approval", {"eid": experiment.eid, "do": [list(x) for x in experiment.do], "n": experiment.n,
                                                   "cost": experiment.cost, "executor_id": self.executor.id,
                                                   "approved": bool(ap and ap.approved), "approver_id": ap.approver_id if ap else None,
                                                   "note": ap.note if ap else "no approver supplied"})
            if ap is None or not ap.approved:
                raise ApprovalRequired(f"experiment {experiment.eid!r} on a real system requires explicit approval; none was granted")
        index = len(self.outcomes)
        out = self.executor.run(experiment, index)
        if out.index != index or out.provenance != self.executor.provenance:
            raise IntegrityError("executor returned an outcome with the wrong index or provenance")
        self._check_outcome_shape(out, experiment.eid, experiment.do, experiment.n)
        self._record(out, experiment.cost)
        return out

    # ------------------------------------------------------------------ conclusion
    def _split_bf(self, top: int) -> Dict[str, Dict[str, float]]:
        res = {}
        for j, s in enumerate(self.scms):
            if j != top:
                res[s.hid] = {"observational": float(self.acc.ll_obs[top] - self.acc.ll_obs[j]),
                              "interventional": float(self.acc.ll_int[top] - self.acc.ll_int[j])}
        return res

    def conclude(self, record: bool = True) -> Conclusion:
        n_obs = sum(1 for o in self.outcomes if not o.do)
        n_int = len(self.outcomes) - n_obs
        names = [s.hid for s in self.scms]
        if self.exhausted:
            c = Conclusion("out_of_space", "", (), (), 0.0, n_obs, n_int, None,
                           "every hypothesis assigns zero probability to an observed outcome: the truth is outside the space", self.rule)
            return self._finish(c, record)
        post = self.posterior
        order = np.argsort(-post, kind="stable")
        top = int(order[0])
        cum, cs = 0.0, []
        for j in order:
            cs.append(names[int(j)])
            cum += float(post[int(j)])
            if cum >= self.rule.tau:
                break
        ranking = tuple((names[int(j)], float(post[int(j)])) for j in order)
        if not self.outcomes:
            return self._finish(Conclusion("unresolved", names[top], ranking, tuple(cs), None, 0, 0, None, "no experiment has been run", self.rule), record)
        seed = derive_seed("cee-gof", self.digest, "|".join(o.digest() for o in self.outcomes))
        gof = gof_pvalue(self.scms, self.outcomes, self.rule.n_boot, seed)
        data_log_bf = [float(self.acc.ll_all[top] - self.acc.ll_all[j]) for j in range(len(names)) if j != top]
        min_bf = min(data_log_bf)
        if gof.p < self.rule.alpha_gof:
            c = Conclusion("out_of_space", names[top], ranking, tuple(cs), gof.p, n_obs, n_int, min_bf,
                           f"no hypothesis in the space is consistent with the data (goodness-of-fit p={gof.p:.4g} < {self.rule.alpha_gof}); "
                           f"the posterior is NOT to be trusted", self.rule)
        elif float(post[top]) >= self.rule.tau:
            if min_bf >= math.log(self.rule.bf_min):
                claim = self._claim(top, float(post[top]))
                c = Conclusion("identified", names[top], ranking, tuple(cs), gof.p, n_obs, n_int, min_bf,
                               f"posterior {post[top]:.4f} >= {self.rule.tau}; data-only log Bayes factor over every competitor >= log({self.rule.bf_min}); "
                               f"goodness-of-fit p={gof.p:.3g}", self.rule, (claim,))
            else:
                c = Conclusion("prior_dominated", names[top], ranking, tuple(cs), gof.p, n_obs, n_int, min_bf,
                               f"posterior {post[top]:.4f} >= {self.rule.tau} but the data alone favour it over some competitor by less than "
                               f"a factor {self.rule.bf_min}: the prior, not the experiments, is doing the work", self.rule)
        else:
            c = Conclusion("unresolved", names[top], ranking, tuple(cs), gof.p, n_obs, n_int, min_bf,
                           f"top posterior {post[top]:.4f} < {self.rule.tau}; plausible set {list(cs)}", self.rule)
        return self._finish(c, record)

    def _claim(self, top: int, p: float) -> CausalClaim:
        s = self.scms[top]
        edges, latent = _edges(s)
        bf = self._split_bf(top)
        weakest = min(bf, key=lambda h: bf[h]["observational"] + bf[h]["interventional"])
        o, i = bf[weakest]["observational"], bf[weakest]["interventional"]
        regime = "mixed" if (o > 1e-9 and i > 1e-9) else "interventional" if i > 1e-9 else "observational" if o > 1e-9 else "none"
        digs = tuple(x.digest() for x in self.outcomes)
        provs = tuple(sorted({x.provenance.value for x in self.outcomes}))
        stmt = (f"Within the closed space {[x.hid for x in self.scms]}: '{s.hid}' (edges {[f'{a}->{b}' for a, b in edges]}"
                f"{', latent ' + str(list(latent)) if latent else ''}) has posterior {p:.3f}; separated from its closest competitor "
                f"('{weakest}') by {regime} data; outcomes are {'/'.join(provs)}.")
        cid = sha256_obj({"space": self.digest, "h": s.hid, "p": round(p, 9), "outcomes": list(digs)})[:16]
        return CausalClaim(cid, s.hid, edges, latent, p, regime, bf, len(self.outcomes), digs, provs, self.digest, stmt)

    def _finish(self, c: Conclusion, record: bool) -> Conclusion:
        if record:
            self.log.append_event("cee_conclusion", c.to_dict())
        return c

    # ------------------------------------------------------------------ closed loop
    def _cover(self, candidates: Sequence[Experiment], approver: Optional[Approver]) -> None:
        """Coverage first (OFF by default): run every candidate intervention once BEFORE any conclusion can be drawn, so that a confident posterior
        cannot end the loop without the experiment that would contradict it.  Fails closed if the budget cannot pay for all of them.  ``max_steps``
        bounds the planner only."""
        done = {o.do for o in self.outcomes}
        todo = [e for e in candidates if e.do not in done]
        if self.spent + sum(e.cost for e in todo) > self.budget.max_cost or len(self.outcomes) + len(todo) > self.budget.max_experiments:
            raise ConfigError("coverage_first needs a budget that pays for every candidate experiment once")
        for e in todo:
            if self.exhausted:
                return
            self.execute(e, approver)

    def run(self, candidates: Sequence[Experiment], chooser: Optional[Chooser] = None, approver: Optional[Approver] = None,
            max_steps: Optional[int] = None) -> Conclusion:
        """Plan, execute and update until the posterior is conclusive, nothing informative is affordable, the chooser stops, or max_steps."""
        cand = list(candidates)
        self._validate_candidates(cand)
        if self.coverage_first:
            self._cover(cand, approver)
        steps = 0
        while not self.exhausted and (max_steps is None or steps < max_steps):
            if self.outcomes and float(self.posterior.max()) >= self.rule.tau:
                c = self.conclude(record=False)
                if c.kind in ("identified", "out_of_space"):
                    return self._finish(c, True)
            entries = self.plan(cand)
            best = self.best(entries)
            chosen: Optional[Experiment]
            if chooser is None:
                chosen = None if best is None else best.experiment
            else:
                chosen = chooser(self, entries)
                if chosen is not None:
                    ok = {p.experiment.eid: p for p in entries if p.affordable}
                    if chosen.eid not in ok or ok[chosen.eid].experiment != chosen:
                        raise ConfigError(f"chooser returned {chosen.eid!r}, which is not an affordable offered candidate")
            self.log.append_event("cee_plan", {"step": len(self.outcomes), "rule": "chooser" if chooser else "max EIG per cost",
                                               "posterior_before": [float(p) for p in self.posterior],
                                               "candidates": [p.to_dict() for p in entries], "chosen": None if chosen is None else chosen.eid})
            if chosen is None:
                break
            self.execute(chosen, approver)
            steps += 1
        return self.conclude()


# ------------------------------------------------------------------------------------------------------------------ verification
def verify_claim(claim: CausalClaim, log: CausalLog, hypotheses: Sequence[SCM], prior: Optional[Sequence[float]] = None,
                 rule: ConclusionRule = ConclusionRule()) -> bool:
    """Re-derive ``claim`` from the log alone: chain intact, outcomes replay to the logged posteriors, and the SAME claim id follows."""
    eng = CEEEngine(hypotheses, None, prior, log=log, rule=rule)
    # the claim must refer to a prefix of the logged outcomes: rebuild an engine on exactly that prefix
    digs = [e["outcome_digest"] for e in log.outcome_records()]
    n = claim.n_outcomes
    if tuple(digs[:n]) != tuple(claim.outcome_digests) or claim.space != eng.digest:
        return False
    prefix = CEEEngine(hypotheses, None, prior, log=CausalLog(log_id=f"verify:{eng.digest}", admit_observed=log.admit_observed), rule=rule)
    for o in eng.outcomes[:n]:
        prefix.ingest(o, eng._costs[o.index])
    c = prefix.conclude(record=False)
    # every field of the claim (statement, hypothesis, edges, posterior, Bayes factors, digests ...) must equal the re-derived claim
    return any(x.claim_id == claim.claim_id and x.to_dict() == claim.to_dict() for x in c.claims)
