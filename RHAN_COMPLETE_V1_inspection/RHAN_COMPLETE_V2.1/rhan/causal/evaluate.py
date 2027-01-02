"""Equal-conditions evaluation of experiment-selection strategies on the SIMULATED causal testbed.

Every strategy faces the same hypotheses, prior, candidate experiments, budget, conclusion rule and — per (truth, run) — the same executor
seed (so the k-th outcome is drawn from the same random stream whichever experiment a strategy chose at step k: common random numbers).
``conditions_hash`` pins all of that; two ``Comparison`` objects are comparable only if their hashes agree.

What this can and cannot show: it measures how well a strategy identifies a hypothesis WITHIN a closed, simulated space.  It says nothing
about real systems, and ``out_of_space`` truths test the engine's guard, not its ability to learn them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.hashing import sha256_obj
from ..core.seed import derive_seed
from ..evaluation.stats import CI, paired_cluster_bootstrap_diff
from ..simulator.causal_sandbox import CausalSandbox
from .engine import Budget, CausalLog, CEEEngine, ConclusionRule, PlanEntry
from .experiments import Experiment, SimulatorExecutor
from .scm import SCM

STRATEGIES = ("eig", "random", "observational", "fixed")


def make_chooser(name: str, candidates: Sequence[Experiment], rng: np.random.Generator) -> Optional[Callable]:
    """Strategy -> engine chooser.  ``None`` means the engine's own planner (maximum EIG per cost among informative, affordable candidates)."""
    cand = list(candidates)
    if name == "eig":
        return None
    if name == "random":
        def choose(engine: CEEEngine, entries: List[PlanEntry]) -> Optional[Experiment]:
            ok = sorted((p.experiment for p in entries if p.affordable), key=lambda e: e.eid)
            return ok[int(rng.integers(len(ok)))] if ok else None
        return choose
    if name == "observational":
        def choose(engine, entries):
            ok = [p.experiment for p in entries if p.affordable and not p.experiment.do]
            return min(ok, key=lambda e: e.eid) if ok else None
        return choose
    if name == "fixed":
        def choose(engine, entries):
            afford = {p.experiment.eid for p in entries if p.affordable}
            for k in range(len(cand)):
                e = cand[(len(engine.outcomes) + k) % len(cand)]
                if e.eid in afford:
                    return e
            return None
        return choose
    raise ValueError(f"unknown strategy {name!r}")


@dataclass(frozen=True)
class RunResult:
    strategy: str
    truth: str
    run: int
    kind: str                       # identified | unresolved | prior_dominated | out_of_space
    top: str
    correct: bool                   # kind == identified and top == truth
    cost: float
    n_experiments: int
    n_interventional: int
    posterior_truth: Optional[float]
    gof_p: Optional[float]

    @property
    def log_loss(self) -> float:
        return float("inf") if not self.posterior_truth else -math.log(self.posterior_truth)


@dataclass(frozen=True)
class Comparison:
    results: Tuple[RunResult, ...]
    conditions: str

    def of(self, strategy: str) -> List[RunResult]:
        return sorted((r for r in self.results if r.strategy == strategy), key=lambda r: (r.truth, r.run))

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for s in sorted({r.strategy for r in self.results}):
            rs = self.of(s)
            ident = [r for r in rs if r.kind == "identified"]
            out[s] = {"n": len(rs), "identified_rate": len(ident) / len(rs), "correct_rate": sum(r.correct for r in rs) / len(rs),
                      "error_among_identified": (sum(not r.correct for r in ident) / len(ident)) if ident else float("nan"),
                      "mean_cost": float(np.mean([r.cost for r in rs])), "mean_log_loss": float(np.mean([r.log_loss for r in rs])),
                      "out_of_space_rate": sum(r.kind == "out_of_space" for r in rs) / len(rs)}
        return out

    def paired(self, a: str, b: str, metric: str = "log_loss", n_boot: int = 2000, seed: int = 0) -> CI:
        """CI for mean(metric_a) - mean(metric_b) over the SAME (truth, run) pairs (clusters = individual runs; they are independent)."""
        ra, rb = self.of(a), self.of(b)
        if [(r.truth, r.run) for r in ra] != [(r.truth, r.run) for r in rb]:
            raise ValueError("strategies were not run on the same (truth, run) pairs")
        get = (lambda r: r.log_loss) if metric == "log_loss" else (lambda r: float(getattr(r, metric)))
        return paired_cluster_bootstrap_diff(np.array([get(r) for r in ra]), np.array([get(r) for r in rb]),
                                             [f"{r.truth}:{r.run}" for r in ra], n_boot=n_boot, seed=seed)


def conditions_hash(hypotheses: Sequence[SCM], prior: Optional[Sequence[float]], candidates: Sequence[Experiment], budget: Budget,
                    rule: ConclusionRule, truths: Mapping[str, SCM], n_runs: int, seed: int, coverage_first: bool = False) -> str:
    protocol = {"coverage_first": True} if coverage_first else {}       # absent when off: existing hashes do not move
    return sha256_obj({**protocol, "h": [s.digest() for s in hypotheses], "prior": None if prior is None else [round(float(p), 12) for p in prior],
                       "cand": [(e.eid, list(e.do), e.n, e.cost) for e in candidates],
                       "budget": [None if math.isinf(budget.max_cost) else budget.max_cost, budget.max_experiments], "rule": rule.__dict__,
                       "truths": {k: v.digest() for k, v in sorted(truths.items())}, "n_runs": n_runs, "seed": seed})[:20]


def run_one(strategy: str, truth: SCM, truth_name: str, run: int, hypotheses: Sequence[SCM], candidates: Sequence[Experiment],
            budget: Budget, rule: ConclusionRule, prior: Optional[Sequence[float]], seed: int,
            coverage_first: bool = False) -> RunResult:
    ex = SimulatorExecutor(CausalSandbox(truth), seed=derive_seed("cee-eval", seed, truth_name, run), executor_id=f"sandbox:{truth_name}:{run}")
    eng = CEEEngine(hypotheses, ex, prior, log=CausalLog(log_id=f"eval:{strategy}:{truth_name}:{run}"), budget=budget, rule=rule, seed=seed,
                    coverage_first=coverage_first and strategy == "eig")      # the planner's protocol; baselines keep their own
    rng = np.random.default_rng(derive_seed("cee-eval-strategy", seed, truth_name, run))
    c = eng.run(candidates, chooser=make_chooser(strategy, candidates, rng))
    post = eng.posterior_dict()
    return RunResult(strategy, truth_name, run, c.kind, c.top, c.kind == "identified" and c.top == truth.hid, eng.spent, len(eng.outcomes),
                     c.n_interventional, post.get(truth.hid), c.gof_p)


def compare_strategies(hypotheses: Sequence[SCM], candidates: Sequence[Experiment], strategies: Sequence[str] = STRATEGIES,
                       truths: Optional[Mapping[str, SCM]] = None, n_runs: int = 20, budget: Budget = Budget(),
                       rule: ConclusionRule = ConclusionRule(), prior: Optional[Sequence[float]] = None, seed: int = 0,
                       coverage_first: bool = False) -> Comparison:
    """Run every strategy on every truth ``n_runs`` times under identical conditions.  ``truths`` defaults to the hypotheses themselves;
    pass an SCM that is NOT in the space to test the out-of-space guard."""
    tr = dict(truths) if truths is not None else {s.hid: s for s in hypotheses}
    res = [run_one(s, t, name, r, hypotheses, candidates, budget, rule, prior, seed, coverage_first)
           for name, t in sorted(tr.items()) for r in range(n_runs) for s in strategies]
    return Comparison(tuple(res), conditions_hash(hypotheses, prior, candidates, budget, rule, tr, n_runs, seed, coverage_first))


@dataclass(frozen=True)
class CalibrationStudy:
    n_runs: int
    n_identified: int
    n_wrong: int
    expected_wrong: float          # sum over identified runs of (1 - posterior of the identified hypothesis): what a calibrated posterior predicts
    z: float                       # (n_wrong - expected_wrong) / sd under independent Bernoulli(1 - posterior); |z| large => miscalibration
    mean_posterior_top: float
    error_rate_ci: Tuple[float, float]   # Wilson 95% for the error rate among identified runs
    p_top: Tuple[float, ...] = ()        # per identified run: posterior probability of the hypothesis it identified (records, so z can be bootstrapped)
    wrong: Tuple[int, ...] = ()          # per identified run: 1 if that identification was wrong (aligned with ``p_top``)


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def calibration_study(hypotheses: Sequence[SCM], candidates: Sequence[Experiment], n_runs: int = 100, budget: Budget = Budget(),
                      rule: ConclusionRule = ConclusionRule(), prior: Optional[Sequence[float]] = None, seed: int = 0,
                      strategy: str = "eig", coverage_first: bool = False) -> CalibrationStudy:
    """Simulation-based calibration: draw the truth FROM THE PRIOR, run a strategy, and compare how often an 'identified' conclusion is wrong with
    what its own posterior predicts.  A Bayesian posterior is calibrated at any data-dependent stopping time, so an exact implementation passes
    (up to Monte-Carlo noise) and a wrong likelihood/prior/do-semantics does not.  Valid only in-space with the stated prior: it checks the
    implementation, not the world."""
    K = len(hypotheses)
    pr = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)
    rng = np.random.default_rng(derive_seed("cee-calib", seed))
    ident, wrong, ptop, wflags = 0, 0, [], []
    for r in range(n_runs):
        k = int(rng.choice(K, p=pr))
        t = hypotheses[k]
        ex = SimulatorExecutor(CausalSandbox(t), seed=derive_seed("cee-calib-ex", seed, r), executor_id=f"calib:{r}")
        eng = CEEEngine(hypotheses, ex, prior, log=CausalLog(log_id=f"calib:{r}"), budget=budget, rule=rule, seed=seed,
                        coverage_first=coverage_first)
        c = eng.run(candidates, chooser=make_chooser(strategy, candidates, np.random.default_rng(derive_seed("cee-calib-s", seed, r))))
        if c.kind == "identified":
            ident += 1
            wrong += int(c.top != t.hid)
            wflags.append(int(c.top != t.hid))
            ptop.append(float(max(eng.posterior)))
    pt = np.array(ptop)
    exp_wrong = float((1.0 - pt).sum()) if ident else 0.0
    var = float((pt * (1.0 - pt)).sum()) if ident else 0.0
    z = (wrong - exp_wrong) / math.sqrt(var) if var > 0 else (0.0 if wrong == exp_wrong else float("inf"))
    return CalibrationStudy(n_runs, ident, wrong, exp_wrong, float(z), float(pt.mean()) if ident else float("nan"), wilson(wrong, ident),
                            tuple(float(x) for x in ptop), tuple(wflags))


def calibration_z(p_top: Sequence[float], wrong: Sequence[int]) -> float:
    """The calibration statistic of ``calibration_study`` from per-run records (so it can be recomputed on resamples).  +inf when the posterior was certain
    yet wrong; 0 when it was certain and right."""
    pt, w = np.asarray(p_top, float), np.asarray(wrong, float)
    var = float((pt * (1.0 - pt)).sum())
    diff = float(w.sum() - (1.0 - pt).sum())
    return diff / math.sqrt(var) if var > 0 else (0.0 if abs(diff) < 1e-9 else math.copysign(float("inf"), diff))
