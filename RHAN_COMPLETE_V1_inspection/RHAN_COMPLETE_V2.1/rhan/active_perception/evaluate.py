"""Run episodes and compare policies under equal conditions.

``run_episode`` drives one policy through one environment; ``compare_policies`` runs every policy on identical episodes and checks the
condition hash (same object, seed, initial view, candidate set, costs, budget) before any number is reported.  Metrics carry
sequence-cluster bootstrap CIs; policy differences are PAIRED over episodes.  All beliefs are UNVALIDATED pooling outputs: NLL here is a
relative diagnostic, not a calibrated log-loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..belief.engine import DecisionConfig
from ..core.errors import LeakageError
from ..core.hashing import sha256_obj
from ..core.provenance import Decision
from ..evaluation.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from .environment import _BaseEnv
from .policies import Policy
from .stopping import SpendBudget, StopRule, terminal_decision
from .types import Action, EpisodeResult, StepRecord


def run_episode(env: _BaseEnv, policy: Policy, seed: int, key: str, stop_rule: Optional[StopRule] = None, annotator=None,
                decision_cfg: DecisionConfig = DecisionConfig()) -> EpisodeResult:
    stop_rule = stop_rule or SpendBudget()
    view = env.reset(seed, key)
    policy.start_episode(key)
    beliefs = [view.belief.copy()]
    reason = env.stop_reason
    while not env.done:
        if annotator is not None:
            view = view.with_signals(annotator.annotate(view))
        why = stop_rule(view)
        if why is not None:
            env.step(Action.stop(why))
            reason = f"stop-rule:{why}"
            break
        a = policy.act(view)
        view = env.step(a)
        reason = env.stop_reason or reason
        if a.kind == "observe":
            beliefs.append(view.belief.copy())
    final = env.integ
    label = env.evaluator_truth()
    p = final.belief
    dec, top = terminal_decision(p, final.n_eff, decision_cfg)
    steps = [StepRecord(t["step"], t["cid"], t["cost"], t["spent"], t["belief"], t["entropy"], t["n_eff"], t["note"]) for t in env.trace]
    nll = float(-np.log(max(p[label], 1e-12)))
    ent = float(-(np.clip(p, 1e-12, 1) * np.log(np.clip(p, 1e-12, 1))).sum())
    th = sha256_obj({"pol": policy.name, "cids": [s.cid for s in steps], "spent": round(env.spent, 9), "belief": p.round(10).tolist()})[:16]
    return EpisodeResult(policy.name, key, env.condition_hash, int(label), p.copy(), beliefs, steps, env.steps, float(env.spent), int(top),
                         bool(top == label), nll, ent, dec.value, reason, th, env.PROVENANCE.value,
                         float(np.mean(env.h_vis[1:])) if len(env.h_vis) > 1 else float("nan"), float(final.n_eff),
                         int(getattr(policy, "predictor_calls", 0)))


@dataclass
class ComparisonReport:
    results: Dict[str, List[EpisodeResult]]
    summary: Dict[str, Dict]
    paired: Dict[str, Dict]
    curves: Dict[str, Dict[str, List[float]]]
    baseline: str
    n_episodes: int

    def to_dict(self) -> Dict:
        return {"baseline": self.baseline, "n_episodes": self.n_episodes, "summary": self.summary, "paired": self.paired,
                "curves": self.curves}

    def table(self) -> str:
        rows = [f"{'policy':16s} {'acc':>7s} {'nll':>7s} {'entropy':>8s} {'views':>6s} {'cost':>6s} {'vis':>6s} {'accept':>7s} {'wrong|acc':>9s}"]
        for n, s in self.summary.items():
            rows.append(f"{n:16s} {s['accuracy']['estimate']:7.3f} {s['nll']['estimate']:7.3f} {s['entropy']['estimate']:8.3f} "
                        f"{s['n_acq']['estimate']:6.2f} {s['spent']['estimate']:6.2f} {s['acq_visibility']:6.3f} {s['accept_rate']:7.3f} {s['accepted_error']:9.3f}")
        return "\n".join(rows)


def assert_equal_conditions(results: Dict[str, List[EpisodeResult]]) -> None:
    names = list(results)
    ref = results[names[0]]
    for n in names[1:]:
        if len(results[n]) != len(ref):
            raise LeakageError(f"policy {n} ran {len(results[n])} episodes, {names[0]} ran {len(ref)}")
        for a, b in zip(ref, results[n]):
            if a.episode_key != b.episode_key or a.condition_hash != b.condition_hash:
                raise LeakageError(f"unequal conditions for episode {a.episode_key}: {names[0]} vs {n} "
                                   f"({a.condition_hash} != {b.condition_hash})")


def compare_policies(make_env: Callable[[int, str], _BaseEnv], policies: Dict[str, Callable[[], Policy]], episode_seeds: Sequence[int],
                     keys: Optional[Sequence[str]] = None, stop_rule: Optional[StopRule] = None, annotator=None,
                     decision_cfg: DecisionConfig = DecisionConfig(), baseline: str = "random", n_boot: int = 500,
                     seed: int = 0, preloaded: Optional[Callable[[int, str], Optional[Dict[str, EpisodeResult]]]] = None,
                     on_episode: Optional[Callable[[int, str, Dict[str, EpisodeResult]], None]] = None) -> ComparisonReport:
    """``preloaded(i, key)`` may return the finished results of episode ``i`` (every policy) from an earlier, interrupted run; such an episode is not
    re-run.  ``on_episode(i, key, results)`` is called after each freshly run episode (checkpoint hook).  Both default to None: behaviour unchanged."""
    keys = list(keys) if keys is not None else [f"ep{s}" for s in episode_seeds]
    results: Dict[str, List[EpisodeResult]] = {n: [] for n in policies}
    for i, (s, k) in enumerate(zip(episode_seeds, keys)):
        cached = preloaded(i, k) if preloaded is not None else None
        if cached is not None:
            for n in policies:
                results[n].append(cached[n])
            continue
        ep: Dict[str, EpisodeResult] = {}
        for n, f in policies.items():
            ep[n] = run_episode(make_env(s, k), f(), s, k, stop_rule, annotator, decision_cfg)
            results[n].append(ep[n])
        if on_episode is not None:
            on_episode(i, k, ep)
    assert_equal_conditions(results)
    clusters = np.array(keys)
    metric = lambda n, f: np.array([f(r) for r in results[n]], float)
    summary: Dict[str, Dict] = {}
    for n in policies:
        acc = metric(n, lambda r: r.correct)
        accepted = np.array([r.decision == Decision.ACCEPT.value for r in results[n]])
        summary[n] = {"accuracy": cluster_bootstrap_ci(acc, clusters, n_boot=n_boot, seed=seed).to_dict(),
                      "nll": cluster_bootstrap_ci(metric(n, lambda r: r.nll), clusters, n_boot=n_boot, seed=seed).to_dict(),
                      "entropy": cluster_bootstrap_ci(metric(n, lambda r: r.entropy), clusters, n_boot=n_boot, seed=seed).to_dict(),
                      "n_acq": cluster_bootstrap_ci(metric(n, lambda r: r.n_acq), clusters, n_boot=n_boot, seed=seed).to_dict(),
                      "spent": cluster_bootstrap_ci(metric(n, lambda r: r.spent), clusters, n_boot=n_boot, seed=seed).to_dict(),
                      "acq_visibility": float(np.nanmean(metric(n, lambda r: r.acq_visibility))) if any(r.n_acq for r in results[n]) else float("nan"),
                      "accept_rate": float(accepted.mean()),
                      "accepted_error": float((~acc.astype(bool))[accepted].mean()) if accepted.any() else float("nan")}
    paired: Dict[str, Dict] = {}
    if baseline in policies:
        for n in policies:
            if n == baseline:
                continue
            paired[n] = {m: paired_cluster_bootstrap_diff(metric(n, f), metric(baseline, f), clusters, n_boot=n_boot, seed=seed).to_dict()
                         for m, f in (("accuracy", lambda r: r.correct), ("nll", lambda r: r.nll), ("entropy", lambda r: r.entropy))}
    kmax = max(r.n_acq for rs in results.values() for r in rs)
    curves: Dict[str, Dict[str, List[float]]] = {}
    for n, rs in results.items():
        acc_k, nll_k = [], []
        for k in range(kmax + 1):
            b = [r.belief_trace[min(k, len(r.belief_trace) - 1)] for r in rs]
            acc_k.append(float(np.mean([int(np.argmax(p) == r.label) for p, r in zip(b, rs)])))
            nll_k.append(float(np.mean([-np.log(max(p[r.label], 1e-12)) for p, r in zip(b, rs)])))
        curves[n] = {"accuracy_by_acquisition": acc_k, "nll_by_acquisition": nll_k}
    return ComparisonReport(results, summary, paired, curves, baseline, len(keys))
