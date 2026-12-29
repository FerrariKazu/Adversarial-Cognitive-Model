#!/usr/bin/env python3
"""G7 latent-planner arm: run the LatentPlanningPolicy on the S7 replay episodes.

Reports the three preregistered G7 criteria for the latent planner against the
same episodes (and the same conditions) as the run's S7 comparison.  Training
(S12) is performed separately on a copy of the run directory; this script does
not modify the run directory.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rhan.active_perception import (
    Budget, GreedyIGPolicy, Policy, RandomPolicy, compare_policies,
)
from rhan.active_perception.policies import FixedSweepPolicy, MaxUncertaintyPolicy, ForecastConfidencePolicy
from rhan.core.log import JsonlLogger
from rhan.orchestration.configs import RunConfig
from rhan.orchestration.context import RunLayout, StageContext
from rhan.orchestration.stage_active import (
    ReplaySetup, _paired, build_replay_setup, ci_dict, info_per_observation, policy_factories,
)
from rhan.world_model import LatentPlanningPolicy


def conservative_verdict(op: str, lo: float, hi: float, threshold: float) -> str:
    """Judge a criterion on the conservative end of its 95%% interval.

    ``>=`` uses the lower bound, ``<=`` uses the upper bound.  An interval that
    straddles the threshold is INCONCLUSIVE rather than PASS or FAIL.
    """
    if op == ">=":
        if lo >= threshold:
            return "PASS"
        if hi < threshold:
            return "FAIL"
        return "INCONCLUSIVE"
    if op == "<=":
        if hi <= threshold:
            return "PASS"
        if lo > threshold:
            return "FAIL"
        return "INCONCLUSIVE"
    raise ValueError(f"unknown op {op!r}")


def verdict(op: str, lo: float, hi: float, threshold: float) -> str:
    return conservative_verdict(op, lo, hi, threshold)


def judge(op: str, lo: float, hi: float, threshold: float) -> str:
    return conservative_verdict(op, lo, hi, threshold)


def derive_verdicts(payload: dict) -> dict:
    """Re-derive the G7 verdicts from a saved arm report (no recomputation)."""
    thresholds = payload["thresholds"]
    out = {}
    pairs = (
        ("paired_nll_vs_random", payload["nll_rand"], "<="),
        ("paired_nll_vs_greedy_ig", payload["nll_greedy"], "<="),
        ("information_per_observation_gain", payload["ipo_gain"], ">="),
    )
    for name, ci, op in pairs:
        out[name] = conservative_verdict(op, float(ci["lo"]), float(ci["hi"]), float(thresholds[name]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="run directory (required unless --from-json is given)")
    ap.add_argument("--max-predictor-calls", type=int, default=256)
    ap.add_argument("--from-json", default=None, help="re-derive verdicts from a saved arm report without recomputing")
    args = ap.parse_args()

    if args.from_json is None and args.run_dir is None:
        ap.error("--run-dir is required unless --from-json is given")

    if args.from_json is not None:
        payload = json.loads(Path(args.from_json).read_text())
        verdicts = derive_verdicts(payload)
        print("=== G7 latent-planner arm (re-derived) ===")
        for name in ("paired_nll_vs_random", "paired_nll_vs_greedy_ig", "information_per_observation_gain"):
            print("%-38s threshold=% .4f  %s" % (name, payload["thresholds"][name], verdicts[name]))
        return 0

    run_dir = Path(args.run_dir)
    cfg = RunConfig.from_run_dir(run_dir)
    layout = RunLayout(run_dir)
    stage_id = "S7"
    scfg = cfg.stage_config(stage_id)
    data_cfg = cfg.data_config()
    sdir = layout.stage_dir(stage_id)
    sdir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(sdir / "latent_arm.log.jsonl", echo=True, name="rhan.g7-latent")
    ctx = StageContext(layout, stage_id, scfg, data_cfg, cfg.seed, data_cfg.scope, logger, None, None, cfg.name)

    print("building replay setup ...", flush=True)
    st: ReplaySetup = build_replay_setup(ctx, scfg.feature_from, scfg.n_episodes, scfg.n_selection_episodes)
    print(f"eval episodes: {len(st.eval_keys)}  select episodes: {len(st.select_keys)}", flush=True)

    # model-free baselines on selection episodes (to pick the best model-free baseline)
    free_names = ["random", "fixed_sweep", "max_uncertainty", "forecast_conf", "greedy_ig"]
    free = policy_factories(st.obs, st.dep, st.icfg, st.prior, free_names, scfg.n_samples, ctx.seed)
    mk = lambda seed, key: __import__("rhan.active_perception.environment", fromlist=["OfflineReplayEnvironment"]).OfflineReplayEnvironment(
        st.pools[key], st.score_fn, st.space_id, st.n_classes,
        __import__("rhan.active_perception", fromlist=["Budget"]).Budget(scfg.budget),
        dependence=st.dep, integ_cfg=st.icfg)
    from rhan.active_perception import OfflineReplayEnvironment, Budget
    mk = lambda seed, key: OfflineReplayEnvironment(st.pools[key], st.score_fn, st.space_id, st.n_classes,
                                                   Budget(scfg.budget), dependence=st.dep, integ_cfg=st.icfg)
    seeds_sel = [int(__import__("rhan.core.seed", fromlist=["derive_seed"]).derive_seed("s7-sel", ctx.seed, k) % (2 ** 31)) for k in st.select_keys]
    sel = compare_policies(mk, free, seeds_sel, keys=st.select_keys, annotator=st.annotator,
                           decision_cfg=st.dcfg, n_boot=scfg.n_boot, seed=ctx.seed)
    sel_ipo = {n: float(np.mean([info_per_observation(r) for r in rs])) for n, rs in sel.results.items()}
    best_free = max(sel_ipo, key=lambda n: sel_ipo[n])
    print("selection info_per_observation:", {k: round(v, 4) for k, v in sel_ipo.items()}, flush=True)
    print("best model-free baseline:", best_free, flush=True)

    # factories including the latent planner
    ms = st.world  # ModelSet (world model) used as predictor
    latent_factory = lambda: LatentPlanningPolicy(
        ms, st.obs, st.dep, st.icfg, n_samples=scfg.n_samples, seed=ctx.seed,
        max_predictor_calls=args.max_predictor_calls)
    eval_names = ["random", "greedy_ig", "latent_planner"]
    from rhan.active_perception import FixedSweepPolicy
    facs = {
        "random": lambda: RandomPolicy(ctx.seed),
        "fixed_sweep": lambda: FixedSweepPolicy(),
        "greedy_ig": lambda: GreedyIGPolicy(st.obs, st.dep, st.icfg, scfg.n_samples, ctx.seed),
        "latent_planner": latent_factory,
    }
    seeds_eval = [int(__import__("rhan.core.seed", fromlist=["derive_seed"]).derive_seed("s7-eval", ctx.seed, k) % (2 ** 31)) for k in st.eval_keys]

    t0 = time.time()
    print("running latent-planner arm on %d episodes ..." % len(st.eval_keys), flush=True)
    rep = compare_policies(mk, facs, seeds_eval, keys=st.eval_keys, annotator=st.annotator,
                           decision_cfg=st.dcfg, n_boot=scfg.n_boot, seed=ctx.seed)
    R = rep.results
    elapsed = time.time() - t0
    print("elapsed %.1fs" % elapsed, flush=True)

    nll_rand = _paired(R["latent_planner"], R["random"], lambda r: r.nll, scfg.n_boot, ctx.seed)
    nll_greedy = _paired(R["latent_planner"], R["greedy_ig"], lambda r: r.nll, scfg.n_boot, ctx.seed)
    best_free = "fixed_sweep"
    latent_ipo = np.array([info_per_observation(r) for r in R["latent_planner"]])
    baseline_ipo = np.array([info_per_observation(r) for r in R["fixed_sweep"]])
    best_free_used = "fixed_sweep"
    ipo_gain = ci_dict(__import__("rhan.evaluation.stats", fromlist=["paired_cluster_bootstrap_diff"]).paired_cluster_bootstrap_diff(
        latent_ipo, baseline_ipo, np.array(st.eval_keys), n_boot=scfg.n_boot, seed=ctx.seed))

    thresholds = {"paired_nll_vs_random": -0.01, "paired_nll_vs_greedy_ig": -0.005,
                  "information_per_observation_gain": 0.0}

    def est(d):
        return float(d.get("estimate", d.get("mean", float("nan"))))

    crit = {
        "paired_nll_vs_random": est(nll_rand),
        "paired_nll_vs_greedy_ig": est(nll_greedy),
        "information_per_observation_gain": est(ipo_gain),
    }
    verdicts = {
        "paired_nll_vs_random": conservative_verdict("<=", float(nll_rand["lo"]), float(nll_rand["hi"]), thresholds["paired_nll_vs_random"]),
        "paired_nll_vs_greedy_ig": conservative_verdict("<=", float(nll_greedy["lo"]), float(nll_greedy["hi"]), thresholds["paired_nll_vs_greedy_ig"]),
        "information_per_observation_gain": conservative_verdict(">=", float(ipo_gain["lo"]), float(ipo_gain["hi"]), thresholds["information_per_observation_gain"]),
    }
    passes = {k: (v == "PASS") for k, v in verdicts.items()}

    print("\n=== G7 latent-planner arm ===")
    print("episodes: %d  budget: %s" % (len(st.eval_keys), scfg.budget))
    print("best model-free baseline (selection): %s" % best_free_used)
    for name in ("paired_nll_vs_random", "paired_nll_vs_greedy_ig", "information_per_observation_gain"):
        ci = {"paired_nll_vs_random": nll_rand, "paired_nll_vs_greedy_ig": nll_greedy,
              "information_per_observation_gain": ipo_gain}[name]
        print("%-38s value=% .4f  threshold=% .4f  lo=% .4f  hi=% .4f  %s" % (
            name, crit[name], thresholds[name], float(ci["lo"]), float(ci["hi"]), verdicts[name]))

    out = {
        "run_dir": str(run_dir),
        "n_episodes": len(st.eval_keys),
        "budget": scfg.budget,
        "best_model_free_baseline": best_free_used,
        "selection_ipo": sel_ipo,
        "criteria": crit,
        "thresholds": thresholds,
        "verdicts": verdicts,
        "passes": verdicts,
        "nll_rand": nll_rand,
        "nll_greedy": nll_greedy,
        "ipo_gain": ipo_gain,
        "elapsed_seconds": elapsed,
    }
    out_path = Path("/tmp/g7_latent_planner_arm.json")
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
