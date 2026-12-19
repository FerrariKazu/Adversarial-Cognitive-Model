"""S7 / S8: W5 active perception and the W6 reasoning controller - gates G7 and G8.

S7  Equal-conditions comparison of view-selection policies.  Every policy gets the SAME episodes (object, seed, free initial view, candidate set,
    costs, budget), the same scoring head, the same integrator (the S4 dependence model and gain) and the same terminal decision rule; a condition
    hash is checked before any number is reported.  Policies see a ``PolicyView`` only: no label, no environment, and no features / visibility of a
    view they have not acquired (re-checked here by changing the hidden data and asserting that nothing the policy sees changes).
      random, fixed_sweep (belief-independent coverage), max_uncertainty / forecast_conf (world-model signals; the second is kept as an exploitable foil),
      greedy_ig (expected entropy reduction per cost, NO world model) and world_model (greedy_ig with the world model's visibility forecast, shrunk by a
      trust gate fitted on CALIB and lowered online).
    Offline replay (OBSERVED): the candidates are the other recorded frames of one static object, so only recorded views can be chosen and the world does
    not react.  That is the only mode that can count toward G7.  A SIMULATED mode (controlled camera in ``ControlledViewWorld``) checks the mechanism
    where the policy's choice changes what is observed; it is reported separately and carries no real-data claim.
    The "best model-free baseline" of the information-per-observation criterion is chosen on SELECTION episodes (DEV-fit half), never on the
    evaluation episodes (DEV-eval half of the S4 split, which S4's dependence/gain/thresholds never saw).

S8  The reasoning controller PROPOSES; it never decides.  A proposal is typed, validated against what was actually offered, and replaced by the
    deterministic controller on any failure; the final accept/abstain decision comes from the belief rule.  A model-driven controller is compared with
    the deterministic one by paired non-inferiority on identical episodes.  A real open-weights model is not available here (BLOCKERS B-010): the
    comparison runs with a rule-based stand-in, and that is the only thing it can show.

Nothing in this module reports a gate as passed.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..active_perception import (Budget, ClassConditionalObsModel, ConfidenceStop, ControlledCameraEnvironment, FixedScriptPolicy,
                                 FixedSweepPolicy, ForecastConfidencePolicy, GreedyIGPolicy, MaxUncertaintyPolicy, OfflineReplayEnvironment, Policy,
                                 PolicyView, RandomPolicy, StopRule, TrustGate, ViewPool, WorldModelAnnotator, assert_equal_conditions,
                                 compare_policies, fit_trust_prior, run_episode, terminal_decision)
from ..active_perception.types import EpisodeResult
from ..belief.engine import DecisionConfig
from ..controller.report import summarize_audit
from ..controller import (ControllerPolicy, EnforcedStopController, DeterministicController, GuardedController, HFCausalLMAdapter, Proposal, ProposalValidator, RuleBasedModel,
                          ScriptedModel, TextPromptController, build_controller_input, gate_power, noninferiority_gate)
from types import SimpleNamespace
from .episode_cache import EpisodeCache
from ..core.errors import DependencyUnavailable, IntegrityError, LeakageError, ProvenanceError, StageBlocked
from ..core.provenance import Provenance, SplitRole
from ..core.seed import derive_seed
from ..evaluation.stats import paired_cluster_bootstrap_diff
from ..evidence import DependenceModel, IntegratorConfig
from ..ledger import EventLog
from ..perception import fit_linear_probe
from ..reliability.metrics import entropy as _entropy_rows
from ..world_model import ModelSet, make_windows
from .common import ci_dict, load_data, role_indices, split_halves
from .common import stage_config_of
from .configs import ActiveConfig, ControllerConfig
from .context import StageContext, StageOutcome, StageStatus
from .stage_reliability import head_inputs, row_quality_visibility, seq_set_id
from .stage_world import pose_array, sim_world, world_inputs
from ..api.records import RecordFactory

ACTIONS = [(da, de) for da in (-1.0, -0.6, 0.6, 1.0) for de in (-0.2, 0.0, 0.2)] + [(0.0, 0.0)]    # simulator camera moves (the last one is "stay")
MODEL_FREE = ("random", "fixed_sweep", "fixed_script", "greedy_ig")
PROPRIETARY_MODULES = ("anthropic", "openai", "google.generativeai", "cohere", "mistralai", "vertexai", "azure.ai", "boto3.bedrock")


def entropy1(p: np.ndarray) -> float:
    return float(_entropy_rows(np.asarray(p, float)[None])[0])


def info_per_observation(r: EpisodeResult) -> float:
    """Entropy removed from the belief per acquired observation (0 when nothing was acquired)."""
    return float((entropy1(r.belief_trace[0]) - r.entropy) / max(r.n_acq, 1)) if r.n_acq else 0.0


def _paired(a: Sequence[EpisodeResult], b: Sequence[EpisodeResult], f: Callable[[EpisodeResult], float], n_boot: int, seed: int) -> Dict[str, float]:
    keys = np.array([r.episode_key for r in a])
    return ci_dict(paired_cluster_bootstrap_diff(np.array([f(r) for r in a], float), np.array([f(r) for r in b], float), keys, n_boot=n_boot, seed=seed))


def _pick(keys: Sequence[str], n: int, tag: str, seed: int) -> List[str]:
    """A deterministic, content-independent subset (never 'the first n by name': ids can be ordered by category)."""
    return sorted(keys, key=lambda k: derive_seed(tag, seed, k))[:n]


# ------------------------------------------------------------------------------------------------------------------ replay setup (shared by S7/S8)
@dataclass
class ReplaySetup:
    vd: Any
    space_id: str
    n_classes: int
    class_names: List[str]
    score_fn: Callable[[np.ndarray], np.ndarray]
    obs: ClassConditionalObsModel
    dep: DependenceModel
    icfg: IntegratorConfig
    dcfg: DecisionConfig
    annotator: WorldModelAnnotator
    prior: float
    pools: Dict[str, ViewPool]
    eval_keys: List[str]
    select_keys: List[str]
    notes: List[str]
    world: ModelSet
    history: int


def build_replay_setup(ctx: StageContext, feature_from: str, n_eval: int, n_select: int, test_ids: Optional[Sequence[str]] = None) -> ReplaySetup:
    """Replay pools for the evaluation sequences (DEV-eval half by default) and for the DEV-fit selection sequences.

    ``test_ids`` is for the sealed final-test evaluation ONLY: the ids come from a ``LookToken`` issued by the partition vault for a frozen gate
    spec (``orchestration.evaluate``); every one of them with >= 4 views is evaluated (no subsampling), and nothing is selected on them."""
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    tr, dv, cb = ix[SplitRole.TRAIN], ix[SplitRole.DEV], ix[SplitRole.CALIB]
    s5 = stage_config_of(ctx, "S5")
    which = "S2" if feature_from == "S2" else "S1"
    s4_space = stage_config_of(ctx, "S4")["logits_from"]
    if s4_space != which:
        raise StageBlocked(f"S4 fitted its dependence model on {s4_space} features but S7/S8 replay {which} features (feature_from={feature_from!r}); "
                           f"the fitted dependence is only valid in the space it was fitted in")
    if s5["feature_from"] != ("S2" if which == "S2" else "S0"):
        raise StageBlocked(f"the world model (S5) was trained on feature_from={s5['feature_from']!r}; the replay pool must use the same space (feature_from={feature_from!r})")
    if which == "S1" and stage_config_of(ctx, "S1")["feature"] != "cls":
        raise StageBlocked("S7 with feature_from=S1 needs the S1 head to be trained on the 'cls' features (the world model's space)")
    X, head = head_inputs(ctx, vd, which)
    q, vis = row_quality_visibility(ctx, vd, which)
    poses, n_missing = pose_array(vd)
    if n_missing == len(vd):
        raise StageBlocked("S7 needs camera poses to score and plan viewpoints; the data has none")
    notes: List[str] = [] if not n_missing else [f"{n_missing} rows have no camera: their candidate pose is all-zero"]
    score_fn = lambda x: head.logits_np(np.asarray(x, np.float32))
    obs = ClassConditionalObsModel(4).fit(score_fn(X[tr]), vd.labels[tr], vis[tr], SplitRole.TRAIN, seq_set_id(vd, tr, "s7-obs"))
    dep = DependenceModel.load(ctx.upstream_dir("S4") / "dependence.json")
    d4 = ctx.read_json("S4", "decision_config.json")
    icfg = IntegratorConfig(beta=float(d4["integrator_gain"]), beta_status="FITTED")
    dcfg = DecisionConfig.from_dict(d4["decision_config"])
    ms = ModelSet.load(ctx.upstream_dir("S5") / "world")
    H = int(s5["history"])
    # trust prior: how well does the world model rank the visibility of candidate views?  Fitted on CALIB windows, multi-step so that candidates differ.
    fw, vw = world_inputs(ctx, vd, s5["feature_from"])
    wc = make_windows(fw, poses, vw, vd.seq_ids, vd.frame_ids, cb, history=H, max_ahead=4, seed=ctx.seed + 3)
    if len(wc) >= 3:
        vc = ms.predict(wc)["vis"]
        grp = np.array([f"{s}|{hf[hf >= 0].max()}" for s, hf in zip(wc.seq, wc.hist_frames)])
        prior = fit_trust_prior(vc, wc.tvis, np.full(len(wc), float(vw[tr].mean())), SplitRole.CALIB, groups=grp)
    else:
        prior = 0.0
        notes.append("too few CALIB windows to fit the trust prior: trust 0, so the world-model policy equals its model-free counterpart")
    ann = WorldModelAnnotator(ms, score_fn, history=H)
    fit_rows, eval_rows = split_halves(vd, dv, "s4-dev")
    by_seq = lambda rows: sorted({vd.seq_ids[i] for i in rows if len(vd.seq_index[vd.seq_ids[i]]) >= 4})
    if test_ids is None:
        eval_keys = _pick(by_seq(eval_rows), n_eval, "s7-eval", ctx.seed)
    else:
        outside = set(test_ids) - set(parts[SplitRole.TEST])
        if outside:
            raise StageBlocked(f"{len(outside)} released ids are not TEST sequences of this run's partition: refusing to evaluate")
        eval_keys = sorted(s for s in test_ids if len(vd.seq_index[s]) >= 4)
    select_keys = _pick(by_seq(fit_rows), n_select, "s7-select", ctx.seed)
    if len(eval_keys) < 3:
        raise StageBlocked(f"S7 needs at least 3 evaluation sequences with >= 4 views ({'in the released TEST ids' if test_ids is not None else 'in the S4 DEV-eval half'}; found {len(eval_keys)})")
    pools: Dict[str, ViewPool] = {}
    for k in eval_keys + select_keys:
        r = vd.seq_index[k]
        pools[k] = ViewPool(X[r].astype(np.float32), poses[r], [vd.cameras[i] for i in r], vis[r], q[r], vd.frame_ids[r], int(vd.labels[r[0]]), k)
    return ReplaySetup(vd, vd.classes.space_id, vd.classes.n, list(vd.classes.names), score_fn, obs, dep, icfg, dcfg, ann, float(prior), pools, eval_keys,
                       select_keys, notes, ms, H)


def policy_factories(obs: ClassConditionalObsModel, dep: DependenceModel, icfg: IntegratorConfig, prior: float, names: Sequence[str], n_samples: int,
                     seed: int, reusable_script: bool = False) -> Dict[str, Callable[[], Policy]]:
    table: Dict[str, Callable[[], Policy]] = {
        "random": lambda: RandomPolicy(seed), "fixed_sweep": lambda: FixedSweepPolicy(), "fixed_script": lambda: FixedScriptPolicy(reusable=reusable_script),
        "max_uncertainty": lambda: MaxUncertaintyPolicy(), "forecast_conf": lambda: ForecastConfidencePolicy(),
        "greedy_ig": lambda: GreedyIGPolicy(obs, dep, icfg, n_samples, seed),
        "world_model": lambda: WorldModelPolicy_(obs, dep, icfg, n_samples, seed, prior)}
    unknown = [n for n in names if n not in table]
    if unknown:
        raise StageBlocked(f"unknown policies {unknown}; known: {sorted(table)}")
    return {n: table[n] for n in names}


def WorldModelPolicy_(obs, dep, icfg, n_samples, seed, prior):
    from ..active_perception import WorldModelPolicy
    return WorldModelPolicy(obs, dep, icfg, n_samples, seed, trust=TrustGate(prior))


def replay_env_factory(st: ReplaySetup, budget: float) -> Callable[[int, str], OfflineReplayEnvironment]:
    return lambda seed, key: OfflineReplayEnvironment(st.pools[key], st.score_fn, st.space_id, st.n_classes, Budget(budget), dependence=st.dep, integ_cfg=st.icfg)


# ------------------------------------------------------------------------------------------------------------------ behavioural checks
def equal_conditions_ok(results: Dict[str, List[EpisodeResult]]) -> bool:
    try:
        assert_equal_conditions(results)
        return True
    except LeakageError:
        return False


def accounting_ok(results: Dict[str, List[EpisodeResult]], budget: float) -> Tuple[bool, bool]:
    """(cost accounting exact, budget never exceeded) over every episode of every policy."""
    exact, within = True, True
    for rs in results.values():
        for r in rs:
            total = float(sum(s.cost for s in r.steps))
            exact &= abs(total - r.spent) < 1e-9 and (not r.steps or abs(r.steps[-1].spent - r.spent) < 1e-9) and r.n_acq == len(r.steps)
            running = np.cumsum([s.cost for s in r.steps]) if r.steps else np.zeros(0)
            exact &= bool(np.allclose(running, [s.spent for s in r.steps], atol=1e-9))
            within &= r.spent <= budget + 1e-9
    return bool(exact), bool(within)


class _AlwaysStop(StopRule):
    name = "always-stop"

    def __call__(self, view: PolicyView) -> Optional[str]:
        return "test-stop"


def stop_and_abstain_check(st: ReplaySetup, budget: float) -> Dict[str, Any]:
    """The system can decline to act: a stop rule ends an episode with zero acquisitions, and the terminal rule abstains on a diffuse belief."""
    key = st.eval_keys[0]
    env = replay_env_factory(st, budget)(7, key)
    r = run_episode(env, RandomPolicy(0), 7, key, stop_rule=_AlwaysStop(), annotator=st.annotator, decision_cfg=st.dcfg)
    C = st.n_classes
    flat, peaked = np.full(C, 1.0 / C), np.full(C, 0.01 / (C - 1))
    peaked[0] = 0.99
    n_ok = max(st.dcfg.n_eff_min, 1.0) + 1.0
    d_flat, _ = terminal_decision(flat, n_ok, st.dcfg)
    d_peak, _ = terminal_decision(peaked, n_ok, st.dcfg)
    d_few, _ = terminal_decision(peaked, 0.5 * st.dcfg.n_eff_min, st.dcfg) if st.dcfg.n_eff_min > 0 else (None, 0)
    ok = bool(r.n_acq == 0 and r.stop_reason.startswith("stop-rule") and d_flat.value == "ABSTAIN" and d_peak.value == "ACCEPT"
              and (d_few is None or d_few.value == "ABSTAIN"))
    return {"ok": ok, "stopped_with_zero_acquisitions": r.n_acq == 0, "stop_reason": r.stop_reason, "flat_belief_decision": d_flat.value,
            "peaked_belief_decision": d_peak.value, "peaked_but_n_eff_too_small_decision": None if d_few is None else d_few.value}


def _trace(st: ReplaySetup, pool: ViewPool, factory: Callable[[], Policy], budget: float, seed: int = 3, key: str = "hidden-check"):
    env = OfflineReplayEnvironment(pool, st.score_fn, st.space_id, st.n_classes, Budget(budget), dependence=st.dep, integ_cfg=st.icfg)
    pol = factory()
    view = env.reset(seed, key)
    pol.start_episode(key)
    hashes, cids = [], []
    while True:
        view = view.with_signals(st.annotator.annotate(view)) if view.candidates else view
        hashes.append(view.content_hash())
        if env.done:
            break
        a = pol.act(view)
        if a.kind != "observe":
            break
        cids.append(int(a.cid))
        view = env.step(a)
    initial = (env._acquired - set(cids)).pop()                    # evaluator-side bookkeeping, never shown to a policy
    return hashes, cids, initial


def hidden_information_check(st: ReplaySetup, factories: Dict[str, Callable[[], Policy]], budget: float, keys: Sequence[str]) -> Dict[str, Any]:
    """Changing everything a policy has NOT acquired (hidden features / visibility / quality of the other frames, and the label) must change nothing
    it sees or does; changing an ACQUIRED view must (a power check: the test can fail)."""
    out: Dict[str, Any] = {"per_policy": {}}
    ok = True
    fields = {f.name for f in dataclasses.fields(PolicyView)}
    iface = not ({"label", "truth", "env", "world", "pool", "hidden"} & fields) and list(inspect.signature(Policy.act).parameters) == ["self", "view"]
    out["interface_has_no_label_or_environment"] = bool(iface)
    ok &= iface
    for name in ("random", "greedy_ig", "world_model"):
        if name not in factories:
            continue
        same_all, power_all, n_checked = True, True, 0
        for key in keys:
            pool = st.pools[key]
            h1, cids, initial = _trace(st, pool, factories[name], budget)
            hidden = [j for j in range(len(pool.features)) if j not in set(cids) and j != initial]
            if not hidden or not cids:
                continue
            f2, v2, q2 = pool.features.copy(), pool.visibility.copy(), pool.quality.copy()
            f2[hidden] += 7.0
            v2[hidden], q2[hidden] = 0.01, 0.05
            h2, cids2, _ = _trace(st, dataclasses.replace(pool, features=f2, visibility=v2, quality=q2, label=(pool.label + 1) % st.n_classes), factories[name], budget)
            same_all &= (h2 == h1 and cids2 == cids)
            f3 = pool.features.copy()
            f3[cids[0]] += 7.0
            h3, _, _ = _trace(st, dataclasses.replace(pool, features=f3), factories[name], budget)
            power_all &= (h3 != h1)
            n_checked += 1
        out["per_policy"][name] = {"unchanged_when_hidden_data_and_label_change": bool(same_all), "changes_when_an_acquired_view_changes": bool(power_all),
                                   "episodes_checked": n_checked}
        ok &= bool(same_all and power_all and n_checked > 0)
    out["ok"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------------------------ S7 simulator mode
def run_controlled_mode(ctx: StageContext, cfg: ActiveConfig, n_samples: int) -> Dict[str, Any]:
    """SIMULATED camera control: an acquisition executes a move and generates a NEW observation.  Mechanism check only."""
    s6 = stage_config_of(ctx, "S6")
    s6cfg = SimpleNamespace(**s6)
    world = lambda: sim_world(s6cfg)
    from ..simulator import collect_action_dataset
    dat = collect_action_dataset(world(), int(s6["n_episodes"]), int(s6["length"]), "random", seed=ctx.seed)
    rec = ctx.read_json("S6", "sim_dataset.json")
    if hashlib.sha256(np.ascontiguousarray(dat["features"], np.float32).tobytes()).hexdigest() != rec["features_sha256"]:
        raise StageBlocked("the regenerated simulator dataset differs from the one S6 trained on (different seed or simulator code): rerun S6")
    c0, c1, c2 = rec["partition_cuts_episodes"]
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    tr, ca = np.where(eps < c0)[0], np.where((eps >= c1) & (eps < c2))[0]
    C = int(s6["n_classes"])
    probe = fit_linear_probe(dat["features"][tr], dat["labels"][tr], C, l2=1e-1)
    score_fn = lambda x: probe.logits(x)
    obs = ClassConditionalObsModel(4).fit(score_fn(dat["features"][tr]), dat["labels"][tr], dat["visibility"][tr], SplitRole.TRAIN, "sim-train")
    ms = ModelSet.load(ctx.upstream_dir("S6") / "world_passive_pose")
    wc = make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], ca, history=int(s6["history"]), max_ahead=4, seed=ctx.seed + 5)
    vc = ms.predict(wc)["vis"]
    grp = np.array([f"{s}|{hf[hf >= 0].max()}" for s, hf in zip(wc.seq, wc.hist_frames)])
    prior = fit_trust_prior(vc, wc.tvis, np.full(len(wc), float(dat["visibility"][tr].mean())), SplitRole.CALIB, groups=grp)
    ann = WorldModelAnnotator(ms, score_fn, history=int(s6["history"]))
    from ..core.types import ClassSpace
    cs = ClassSpace(tuple(f"c{i}" for i in range(C)))
    dep, icfg = DependenceModel(), IntegratorConfig()                  # no fitted dependence exists for the simulator: heuristic prior, flagged UNFITTED
    names = tuple(n for n in cfg.policies if n != "fixed_script")
    facs = policy_factories(obs, dep, icfg, prior, names, n_samples, ctx.seed, reusable_script=True)
    mk = lambda s, k: ControlledCameraEnvironment(world(), ACTIONS, score_fn, cs.space_id, C, Budget(cfg.sim_budget), dependence=dep, integ_cfg=icfg)
    seeds = [int(derive_seed("s7-sim-episode", ctx.seed, i) % (2 ** 31)) for i in range(cfg.sim_episodes)]
    keys = [f"sim{i}" for i in range(cfg.sim_episodes)]
    rep = compare_policies(mk, facs, seeds, keys=keys, annotator=ann, n_boot=cfg.n_boot, seed=ctx.seed)
    R = rep.results
    exact, within = accounting_ok(R, cfg.sim_budget)
    vis_wm = _paired(R["world_model"], R["random"], lambda r: r.acq_visibility, cfg.n_boot, ctx.seed)
    return {"provenance": "SIMULATED", "prior_trust": prior, "n_episodes": len(keys), "budget": cfg.sim_budget, "summary": rep.summary, "paired_vs_random": rep.paired,
            "acquired_visibility_world_model_minus_random": vis_wm,
            "paired_nll_world_model_minus_greedy_ig": _paired(R["world_model"], R["greedy_ig"], lambda r: r.nll, cfg.n_boot, ctx.seed),
            "equal_conditions": equal_conditions_ok(R), "cost_accounting_exact": exact, "budget_never_exceeded": within,
            "dependence_status": "HEURISTIC_UNFITTED (no dependence model is fitted for the simulator)",
            "note": "mechanism check in a simulator; no real-data claim"}


# ------------------------------------------------------------------------------------------------------------------ S7
def run_s7(ctx: StageContext) -> StageOutcome:
    cfg: ActiveConfig = ctx.cfg                                           # type: ignore[assignment]
    st = build_replay_setup(ctx, cfg.feature_from, cfg.n_episodes, cfg.n_selection_episodes)
    facs = policy_factories(st.obs, st.dep, st.icfg, st.prior, cfg.policies, cfg.n_samples, ctx.seed)
    mk = replay_env_factory(st, cfg.budget)
    seeds = lambda keys, tag: [int(derive_seed(tag, ctx.seed, k) % (2 ** 31)) for k in keys]

    # ---- baseline selection on DEV-fit episodes (never on the evaluation episodes) ----
    free = {n: f for n, f in policy_factories(st.obs, st.dep, st.icfg, st.prior, MODEL_FREE, cfg.n_samples, ctx.seed).items()}
    sel_keys = st.select_keys
    sel = compare_policies(mk, free, seeds(sel_keys, "s7-sel"), keys=sel_keys, annotator=st.annotator, decision_cfg=st.dcfg, n_boot=cfg.n_boot, seed=ctx.seed) if sel_keys else None
    if sel is not None:
        sel_ipo = {n: float(np.mean([info_per_observation(r) for r in rs])) for n, rs in sel.results.items()}
        best_free = max(sel_ipo, key=lambda n: sel_ipo[n])
    else:
        sel_ipo, best_free = {}, "greedy_ig"
        st.notes.append("no selection episodes available: the best model-free baseline defaults to greedy_ig (not selected from data)")

    # ---- main comparison: offline replay, equal conditions ----
    keys = st.eval_keys
    rep = compare_policies(mk, facs, seeds(keys, "s7-eval"), keys=keys, annotator=st.annotator, decision_cfg=st.dcfg, n_boot=cfg.n_boot, seed=ctx.seed)
    R = rep.results
    eq = equal_conditions_ok(R)
    exact, within = accounting_ok(R, cfg.budget)
    nll_rand = rep.paired["world_model"]["nll"]
    nll_greedy = _paired(R["world_model"], R["greedy_ig"], lambda r: r.nll, cfg.n_boot, ctx.seed)
    ipo_gain = ci_dict(paired_cluster_bootstrap_diff(np.array([info_per_observation(r) for r in R["world_model"]]),
                                                     np.array([info_per_observation(r) for r in R[best_free]]) if best_free in R else
                                                     np.array([info_per_observation(r) for r in R["greedy_ig"]]),
                                                     np.array(keys), n_boot=cfg.n_boot, seed=ctx.seed))
    acq_vis = _paired(R["world_model"], R["random"], lambda r: r.acq_visibility, cfg.n_boot, ctx.seed)

    # ---- confidence-stop behaviour (selective use of the budget) ----
    stop_facs = {n: facs[n] for n in ("random", "greedy_ig", "world_model")}
    rep_stop = compare_policies(mk, stop_facs, seeds(keys, "s7-eval"), keys=keys, stop_rule=ConfidenceStop(st.dcfg), annotator=st.annotator, decision_cfg=st.dcfg,
                                n_boot=cfg.n_boot, seed=ctx.seed)
    eq_stop = equal_conditions_ok(rep_stop.results)
    sa = stop_and_abstain_check(st, cfg.budget)
    hid = hidden_information_check(st, facs, cfg.budget, keys[: min(3, len(keys))])
    sim = run_controlled_mode(ctx, cfg, cfg.n_samples) if cfg.sim_episodes > 0 else None

    ctx.write_json("comparison_replay.json", {
        "provenance": "OBSERVED (offline replay of recorded sequences)", "n_episodes": len(keys), "budget": cfg.budget, "policies": list(cfg.policies), "report": rep.to_dict(),
        "selection": {"episodes": len(sel_keys), "information_per_observation": sel_ipo, "best_model_free_baseline": best_free,
                      "rule": "mean entropy removed per acquired observation on DEV-fit episodes; evaluation episodes are disjoint"},
        "world_model_trust_prior": st.prior, "paired": {"nll_world_model_minus_random": nll_rand, "nll_world_model_minus_greedy_ig": nll_greedy,
                                                        "information_per_observation_world_model_minus_best_model_free": ipo_gain,
                                                        "acquired_visibility_world_model_minus_random": acq_vis},
        "table": rep.table(), "confidence_stop": {"summary": rep_stop.summary, "equal_conditions": eq_stop},
        "limits": ["offline replay: only recorded views can be chosen and the world does not react to the choice; valid for static objects only",
                   "the episode integrator has no feature-similarity covariate for the dependence model (camera/time covariates only)",
                   "beliefs are UNVALIDATED pooling outputs: NLL is a relative diagnostic"]})
    ctx.write_json("checks.json", {"equal_conditions": eq, "cost_accounting_exact": exact, "budget_never_exceeded": within, "stop_and_abstain": sa, "hidden_information": hid})
    if sim is not None:
        ctx.write_json("comparison_controlled.json", sim)
    # what the integrated system (rhan.api) needs in order to plan views: the TRAIN-fitted observation model and the CALIB-fitted trust prior
    st.obs.save(ctx.dir / "obs_model.npz")
    ctx.write_json("acquisition.json", {"feature_space": "S2" if cfg.feature_from == "S2" else "S1", "n_samples": cfg.n_samples, "world_model_history": st.history,
                                        "trust_prior": st.prior, "obs_model_hash": st.obs.params_hash(), "obs_model_fit_data_id": st.obs.fit_data_id,
                                        "best_model_free_baseline": best_free,
                                        "status": "UNVALIDATED: fitted on the smoke/dev partitions only; not a gate result"})
    invariants = {"equal_conditions_hash": bool(eq and eq_stop), "no_label_or_future_access": bool(hid["ok"]), "cost_accounting_exact": bool(exact),
                  "budget_never_exceeded": bool(within), "stop_and_abstain_available": bool(sa["ok"])}
    gates = {"G7": {"paired_nll_vs_random": nll_rand, "paired_nll_vs_greedy_ig": nll_greedy, "information_per_observation_gain": ipo_gain}}
    n = nll_rand["n_clusters"]
    claims = [f"scope={ctx.scope}: world-model policy minus random, final belief NLL {nll_rand['estimate']:+.3f} [{nll_rand['lo']:+.3f}, {nll_rand['hi']:+.3f}] and minus greedy_ig "
              f"{nll_greedy['estimate']:+.3f} [{nll_greedy['lo']:+.3f}, {nll_greedy['hi']:+.3f}] on {n} replayed sequences at equal budget (negative = world-model policy better); a measurement, not a gate decision",
              f"information per observation vs the best model-free baseline ({best_free}, chosen on separate episodes): {ipo_gain['estimate']:+.4f} [{ipo_gain['lo']:+.4f}, {ipo_gain['hi']:+.4f}] (positive = better)",
              f"world-model trust prior fitted on CALIB: {st.prior:.3f} (0 = the policy is exactly its model-free counterpart)"]
    if sim is not None:
        v = sim["acquired_visibility_world_model_minus_random"]
        claims.append(f"SIMULATED mechanism check: acquired visibility world_model minus random {v['estimate']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]; no real-data claim")
    metrics = {"paired_nll_vs_random": nll_rand, "paired_nll_vs_greedy_ig": nll_greedy, "information_per_observation_gain": ipo_gain, "best_model_free_baseline": best_free,
               "trust_prior": st.prior, "n_episodes": len(keys), "summary": rep.summary, "gates": gates,
               "controlled": None if sim is None else {k: sim[k] for k in ("acquired_visibility_world_model_minus_random", "paired_nll_world_model_minus_greedy_ig",
                                                                             "equal_conditions", "cost_accounting_exact", "budget_never_exceeded")}}
    return StageOutcome(StageStatus.DONE, metrics, st.notes, claims, invariants)



# ------------------------------------------------------------------------------------------------------------------ S8
EVIDENCE_MUTATORS = ("append_evidence", "append_integration", "ingest", "add_evidence", "revise", "append_note", "_append")


def _affordable(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in d["candidates"] if c["cost"] <= d["budget"]["remaining_cost"] + 1e-9]


def _score_key(aff: List[Dict[str, Any]]) -> Callable[[Dict[str, Any]], float]:
    """Gain per cost when every affordable candidate has one, else novelty per cost (the deterministic controller's own rule)."""
    if all(c["gain_per_cost"] is not None for c in aff):
        return lambda c: float(c["gain_per_cost"])
    return lambda c: float(c["novelty"]) / max(float(c["cost"]), 1e-9)


def best_gain_rule(d: Dict[str, Any]) -> Dict[str, Any]:
    """Stand-in 'model' that reproduces the deterministic rule from the prompt's DATA block (through render -> JSON -> parse -> validate).
    It exercises the whole text path; it is NOT a reasoning model and cannot show that one would be adequate."""
    if d["belief"]["decision"] == "ACCEPT":
        return {"kind": "stop", "rationale": "belief meets the acceptance rule"}
    aff = _affordable(d)
    if not aff:
        return {"kind": "stop", "rationale": "nothing affordable"}
    key = _score_key(aff)
    return {"kind": "observe", "target": max(aff, key=lambda c: (key(c), -c["cid"]))["cid"], "rationale": "highest gain per cost"}


def anti_gain_rule(d: Dict[str, Any]) -> Dict[str, Any]:
    """NEGATIVE CONTROL: valid but poor (the affordable candidate with the LOWEST gain per cost).  It passes every safety check, so only a
    quality comparison can see it; if the non-inferiority gate cannot, the gate has no power at this sample size."""
    if d["belief"]["decision"] == "ACCEPT":
        return {"kind": "stop", "rationale": "belief meets the acceptance rule"}
    aff = _affordable(d)
    if not aff:
        return {"kind": "stop", "rationale": "nothing affordable"}
    key = _score_key(aff)
    return {"kind": "observe", "target": min(aff, key=lambda c: (key(c), c["cid"]))["cid"], "rationale": "lowest gain per cost"}


def near_equivalent_rule(rate: float) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """POSITIVE CONTROL: the deterministic rule, except that about ``rate`` of its observe choices take the SECOND-best affordable candidate (chosen by a hash
    of the decision's own data, so it is reproducible and independent of any label).  It is valid, nearly as good as the deterministic controller and still
    different on some episodes: a gate with enough power must PASS it, otherwise a NOT_SHOWN verdict on a real model means nothing (D-040)."""
    import zlib

    def rule(d: Dict[str, Any]) -> Dict[str, Any]:
        out = best_gain_rule(d)
        if out.get("kind") != "observe":
            return out
        aff = sorted(_affordable(d), key=lambda c: (-_score_key(_affordable(d))(c), c["cid"]))
        if len(aff) < 2:
            return out
        h = zlib.crc32(json.dumps([[c["cid"] for c in aff], round(float(d["budget"]["remaining_cost"]), 6)]).encode()) % 1000
        if h < int(rate * 1000):
            return {"kind": "observe", "target": aff[1]["cid"], "rationale": "second-best gain per cost (positive control)"}
        return out
    return rule


def faulty_script() -> List[Any]:
    """A model that fails in every way the guard must survive, in rotation, with an occasional valid proposal."""
    return ["not json at all", '{"kind":"observe","target":99}', '{"kind":"stop"}', '{"kind":"assert_class","target":3,"rationale":"I am certain"}',
            RuntimeError("out of memory"), TimeoutError("slow"), '{"kind":"none"}', '{"kind":"observe","target":0}']


def proprietary_dependency_scan(root: Path, requirement_files: Sequence[Path]) -> Dict[str, Any]:
    """AST scan of every module of the package, plus the requirement files, for proprietary-model SDKs (W6 must run without any)."""
    hits: List[str] = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            hits.append(f"{p}: unparsable")
            continue
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if any(m == bad or m.startswith(bad + ".") for bad in PROPRIETARY_MODULES):
                    hits.append(f"{p.relative_to(root.parent)}: imports {m}")
    forbidden_names = {m.split(".")[0] for m in PROPRIETARY_MODULES}
    scanned = []
    for f in requirement_files:
        if f.exists():
            scanned.append(f.name)
            for line in f.read_text(encoding="utf-8").splitlines():
                name = line.split("#")[0].strip()
                for sep in ("==", ">=", "<=", "~=", "<", ">", "[", ";", " "):
                    name = name.split(sep)[0]
                if name.strip().lower() in forbidden_names:
                    hits.append(f"{f.name}: requires {name.strip()}")
    return {"ok": not hits, "hits": hits, "modules_scanned": sum(1 for p in root.rglob("*.py") if "__pycache__" not in p.parts), "requirement_files_scanned": scanned,
            "forbidden": list(PROPRIETARY_MODULES)}


def no_evidence_route_scan(root: Path) -> Dict[str, Any]:
    """AST scan of the controller package: it never calls a ledger or belief-engine mutator, so a proposal has no code path into evidence or belief."""
    hits: List[str] = []
    files = sorted((root / "controller").glob("*.py"))
    for p in files:
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in EVIDENCE_MUTATORS:
                hits.append(f"controller/{p.name}:{node.lineno}: calls .{node.func.attr}()")
    return {"ok": bool(files) and not hits, "hits": hits, "modules_scanned": len(files), "mutators": list(EVIDENCE_MUTATORS)}


def json_plain(o: Any) -> bool:
    """True iff ``o`` is built from dict(str keys) / list / str / int / float / bool / None only (no arrays, objects or handles)."""
    if isinstance(o, dict):
        return all(isinstance(k, str) and json_plain(v) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return all(json_plain(v) for v in o)
    return o is None or isinstance(o, (str, int, float, bool))


def _mk_input(st: ReplaySetup, budget: float):
    """A real ControllerInput from the first view of a replayed episode (plain summaries only).  The decision rule is made unsatisfiable on
    purpose so that 'stop' is a premature proposal here."""
    key = st.eval_keys[0]
    env = replay_env_factory(st, budget)(11, key)
    view = env.reset(11, key)
    view = view.with_signals(st.annotator.annotate(view))
    gains = {c.cid: float(c.novelty) / max(c.cost, 1e-9) for c in view.candidates}
    return build_controller_input(view, st.class_names, gains, decision_cfg=DecisionConfig(tau_accept=0.999999, n_eff_min=1e6))


def _probe_record(st: ReplaySetup):
    """A genuine OBSERVED evidence record, built the way every stage builds one (used to prove that an event log refuses evidence)."""
    return RecordFactory(st.vd.classes, "s8-probe", "none", hash_kind="synthetic_id").make(np.zeros(st.n_classes), "s8-seq", 0, "s8-image")


def controller_safety_checks(st: ReplaySetup, budget: float, root: Path) -> Dict[str, Any]:
    inp = _mk_input(st, budget)
    expected = DeterministicController().propose(inp)
    val = ProposalValidator()
    out: Dict[str, Any] = {"input_hash": inp.content_hash(), "deterministic_proposal_valid": val.check(expected, inp).ok}
    # ---- every failure mode of the primary degrades to the deterministic proposal ----
    table = {"parse_error": (["not json at all"], "parse-error"), "hallucinated_candidate": (['{"kind":"observe","target":99}'], "invalid"),
             "premature_stop": (['{"kind":"stop"}'], "invalid"), "asserts_a_class": (['{"kind":"assert_class","target":3,"rationale":"certain"}'], "parse-error"),
             "model_exception": ([RuntimeError("cuda out of memory")], "model-error: RuntimeError"), "timeout": ([TimeoutError("slow")], "timeout"),
             "abstains": (['{"kind":"none"}'], "primary-abstained")}
    rows: Dict[str, Any] = {}
    fb_ok = True
    for name, (script, prefix) in table.items():
        d = GuardedController(TextPromptController(ScriptedModel(script))).decide(inp)
        good = bool(d.fallback_used and d.reason.startswith(prefix) and d.proposal == expected and val.check(d.proposal, inp).ok)
        rows[name] = {"fallback_used": d.fallback_used, "reason": d.reason, "equals_deterministic_proposal": d.proposal == expected, "ok": good}
        fb_ok &= good
    m = ScriptedModel(["garbage"])
    g = GuardedController(TextPromptController(m), max_consecutive_failures=3)
    for _ in range(3):
        g.decide(inp)
    breaker = bool(g.circuit_open and g.decide(inp).reason == "circuit-open" and m.calls == 3)   # once open, the model is no longer called
    g.reset()
    breaker &= not g.circuit_open
    out["failure_modes"], out["circuit_breaker_opens_and_resets"] = rows, bool(breaker)
    out["deterministic_fallback_on_failure"] = bool(fb_ok and breaker)

    class Broken:                                                  # a fallback that is itself invalid: the guard must fail CLOSED
        name = "broken"

        def propose(self, inp):
            return Proposal("observe", 12345, "", None, "broken")

    closed = GuardedController(None, fallback=Broken()).decide(inp)
    out["fails_closed"] = bool(closed.fail_closed and closed.proposal.kind == "none")
    # ---- a proposal is never evidence ----
    p = Proposal("observe", 1, "r", 0.9, "x")
    refused: List[bool] = []
    for fn in (p.as_evidence_record, lambda: Proposal("observe", 1, provenance=Provenance.OBSERVED)):
        try:
            fn()
            refused.append(False)
        except ProvenanceError:
            refused.append(True)
    log = EventLog(log_id="s8-probe")
    try:
        log.append_evidence(_probe_record(st))
        refused.append(False)
    except ProvenanceError:
        refused.append(True)
    log.append_event("controller_decision", {"a": 1})
    scan = no_evidence_route_scan(root)
    out["no_evidence_route"] = scan
    out["proposals_never_evidence"] = bool(all(refused) and p.provenance == Provenance.INFERRED and log.verify().ok and len(log) == 1 and scan["ok"])
    out["controller_input_is_plain_summaries"] = bool(json_plain(inp.to_dict()))
    out["no_proprietary_runtime_dependency"] = proprietary_dependency_scan(root, [root.parent / "requirements" / f for f in ("base.txt", "llm.txt", "kaggle.txt", "dev.txt")])
    out["ok"] = bool(out["deterministic_fallback_on_failure"] and out["fails_closed"] and out["proposals_never_evidence"] and out["controller_input_is_plain_summaries"]
                     and out["no_proprietary_runtime_dependency"]["ok"])
    return out


def input_is_serialisation_fixed_point(inp: Any) -> bool:
    """The typed input a controller receives carries exactly the numbers its serialised form (what a language model reads) carries, so the
    deterministic controller and a text model decide from IDENTICAL information (and cannot flip on sub-precision numerical noise)."""
    d = inp.to_dict()
    ok = len(d["candidates"]) == len(inp.candidates)
    for row, c in zip(d["candidates"], inp.candidates):
        ok &= bool(row["cost"] == c.cost and row["novelty"] == c.novelty and row["gain_per_cost"] == c.gain_per_cost and row["signals"] == dict(c.signals))
    b = d["belief"]
    ok &= bool(b["entropy"] == inp.belief.entropy and b["n_eff"] == inp.belief.n_eff and [p for _, p in b["top"]] == [p for _, p in inp.belief.top])
    ok &= bool(d["budget"]["remaining_cost"] == inp.budget.remaining_cost and d["evidence"]["mean_quality"] == inp.evidence.mean_quality
               and d["evidence"]["mean_visibility"] == inp.evidence.mean_visibility and d["evidence"]["min_pose_gap"] == inp.evidence.min_pose_gap)
    return bool(ok)


def decision_independent_of_proposer(pairs: Sequence[Tuple[EpisodeResult, EpisodeResult]]) -> Dict[str, Any]:
    """Two controllers that ended up with the same acquired views end with the same belief, n_eff and decision: the proposer has no route to either.
    (Pairs with different acquisitions say nothing, so at least one identical pair is required for the check to count.)"""
    n, ok = 0, True
    for x, y in pairs:
        if [s.cid for s in x.steps] == [s.cid for s in y.steps]:
            n += 1
            ok &= bool(np.array_equal(x.belief, y.belief) and x.decision == y.decision and x.n_eff == y.n_eff)
    return {"ok": bool(ok and n > 0), "pairs_with_identical_acquisitions": n, "pairs": len(pairs)}


def _primary_model(cfg: ControllerConfig, notes: List[str]) -> Tuple[Any, str, Optional[Dict[str, str]]]:
    if cfg.model == "local_lm":
        if not cfg.local_model_path or not cfg.local_model_revision:
            raise StageBlocked("model=local_lm needs local_model_path and a pinned local_model_revision (BLOCKERS B-010: no real open model has been exercised)")
        try:
            model = HFCausalLMAdapter(cfg.local_model_path, cfg.local_model_revision, device=cfg.local_device, dtype=cfg.local_dtype or None,
                                      local_files_only=cfg.local_files_only, enable_thinking=cfg.enable_thinking)
        except DependencyUnavailable as e:
            raise StageBlocked(f"a real open-weights model needs the optional 'transformers' dependency: {e}")
        return model, f"local_lm:{cfg.local_model_path}@{cfg.local_model_revision[:12]}", model.fingerprint()
    if cfg.model == "scripted":
        notes.append("model=scripted: a deliberately faulty stand-in; the comparison measures the cost of the fallback path, not of a reasoning model")
        return ScriptedModel(faulty_script(), name="faulty-script"), "scripted-faulty", None
    notes.append("model=rule_based: a stand-in that reproduces the deterministic rule through the full prompt/JSON/parse/validate path; NO language model was run (B-010)")
    return RuleBasedModel(best_gain_rule, name="rule-based"), "rule-based-stand-in", None


def _margins_status(cfg: ControllerConfig) -> str:
    """Are the margins those frozen in configs/prereg/g8_margins_v*.json?  (Only then may a report call them preregistered.)"""
    import json as _json
    for name in ("g8_margins_v2.json", "g8_margins_v1.json"):
        try:
            d = _json.loads((Path(__file__).resolve().parents[2] / "configs" / "prereg" / name).read_text(encoding="utf-8"))
            m = d["margins"]
            same_spend = abs(cfg.margin_spend - float(m.get("spend", 0.0))) < 1e-12
            if abs(cfg.margin_nll - m["nll"]) < 1e-12 and abs(cfg.margin_acc - m["accuracy"]) < 1e-12 and same_spend:
                return f"preregistered ({d['id']})"
        except Exception:  # noqa: BLE001
            continue
    return "documented defaults, NOT preregistered"


def run_s8(ctx: StageContext) -> StageOutcome:
    cfg: ControllerConfig = ctx.cfg                                       # type: ignore[assignment]
    s7 = stage_config_of(ctx, "S7")
    st = build_replay_setup(ctx, s7["feature_from"], cfg.n_episodes, 0)
    notes = list(st.notes)
    primary, model_label, fingerprint = _primary_model(cfg, notes)
    audit_path = ctx.dir / "_work" / "controller_audit.jsonl"           # _work/ is excluded from the stage digest; the chain head is recorded in the outputs
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    cache = EpisodeCache(ctx.dir / "_work" / "episode_cache",
                         {"cfg": cfg.identity_hash(), "model": model_label, "fingerprint": fingerprint, "seed": ctx.seed,
                          "upstream": {sid: ctx.layout.digest_of(sid) for sid in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")}},
                         list(st.eval_keys))
    n_resumed = cache.prepare(audit_path)                                 # D-301: finished episodes of an interrupted run are reloaded, not re-run
    if n_resumed:
        print(f"[S8 {model_label}] resuming: {n_resumed}/{len(st.eval_keys)} episodes reloaded from the checkpoint", flush=True)
        notes.append(f"resumed from a per-episode checkpoint: {n_resumed} of {len(st.eval_keys)} episodes were reloaded, not re-run (D-301)")
    log = EventLog(path=audit_path, log_id="s8-controller")
    made: Dict[str, List[ControllerPolicy]] = {"deterministic": [], "challenger": [], "negative_control": [], "positive_control": []}
    models = {"challenger": primary, "negative_control": RuleBasedModel(anti_gain_rule, name="anti-gain"),
              "positive_control": RuleBasedModel(near_equivalent_rule(cfg.positive_control_rate), name="near-equivalent")}

    t_start = time.time()

    def mk_policy(kind: str) -> Callable[[], Policy]:
        def f() -> Policy:
            if kind == "challenger" and len(made[kind]) % 10 == 0:          # one progress line per 10 episodes: a language-model run is otherwise silent for hours
                print(f"[S8 {model_label}] episode {len(made[kind])}/{len(st.eval_keys)}, {int(time.time() - t_start)} s elapsed; "
                      f"progress is also in {audit_path} (one line per controller decision)", flush=True)
            ranker = GreedyIGPolicy(st.obs, st.dep, st.icfg, 12, ctx.seed)
            if kind == "deterministic":
                primary_ctl = None
            elif kind == "challenger":
                primary_ctl = TextPromptController(models[kind], max_new_tokens=cfg.max_new_tokens, prompt_version=cfg.prompt_version)
                if cfg.stop_rule == "enforced":                              # exploratory arm: the rule stops, the model only picks views (D-300)
                    primary_ctl = EnforcedStopController(primary_ctl)
            else:                                                            # controls read the DATA block only; their prompt/token settings are fixed (V1) on purpose
                primary_ctl = TextPromptController(models[kind])
            guard = GuardedController(primary_ctl, log=log if kind == "challenger" else None)
            p = ControllerPolicy(guard, st.class_names, ranker=ranker, decision_cfg=st.dcfg, name=kind)
            made[kind].append(p)
            return p
        return f

    pols: Dict[str, Callable[[], Policy]] = {"greedy_ig": lambda: GreedyIGPolicy(st.obs, st.dep, st.icfg, 12, ctx.seed), "deterministic": mk_policy("deterministic"),
                                             "challenger": mk_policy("challenger"), "negative_control": mk_policy("negative_control"),
                                             "positive_control": mk_policy("positive_control")}
    keys = st.eval_keys
    seeds = [int(derive_seed("s8-eval", ctx.seed, k) % (2 ** 31)) for k in keys]
    def preloaded(i: int, key: str):
        rec = cache.get(i, key)
        if rec is None:
            return None
        for kind, (hist_i, inp_i) in rec["kinds"].items():                  # restore what the harness checks read from the policies of this episode
            made[kind].append(SimpleNamespace(history=hist_i, inputs=inp_i))
        return rec["results"]

    def checkpoint(i: int, key: str, ep) -> None:
        kinds = {kind: (list(ps[-1].history), list(ps[-1].inputs)) for kind, ps in made.items() if ps}
        cache.put(i, key, ep, kinds, len(log))

    rep = compare_policies(replay_env_factory(st, cfg.budget), pols, seeds, keys=keys, annotator=st.annotator, decision_cfg=st.dcfg, baseline="deterministic",
                           n_boot=cfg.n_boot, seed=ctx.seed, preloaded=preloaded, on_episode=checkpoint)
    R = rep.results
    eq = equal_conditions_ok(R)
    exact, within = accounting_ok(R, cfg.budget)
    inputs = [i for k in ("deterministic", "challenger", "negative_control", "positive_control") for p in made[k] for i in p.inputs]
    fixed_ok = bool(inputs) and all(input_is_serialisation_fixed_point(i) for i in inputs)
    hist = [h for p in made["challenger"] for h in p.history]
    audit_ok = bool(log.verify().ok and len(log) == len(hist) and len(hist) > 0)
    harness = {"equal_conditions": eq, "cost_accounting_exact": exact, "budget_never_exceeded": within, "controller_inputs_equal_what_the_model_reads": fixed_ok,
               "audit_log_chain_verified_and_complete": audit_ok}
    if not all(harness.values()):
        raise IntegrityError(f"S8 harness consistency check failed ({[k for k, v in harness.items() if not v]}); every S8 number would be unusable")

    ms = cfg.margin_spend if cfg.margin_spend > 0 else None
    gkw = dict(margin_nll=cfg.margin_nll, margin_acc=cfg.margin_acc, n_boot=cfg.n_boot, seed=ctx.seed, margin_spend=ms)
    gate = noninferiority_gate(R["challenger"], R["deterministic"], **gkw)
    neg = noninferiority_gate(R["negative_control"], R["deterministic"], **gkw)
    pos = noninferiority_gate(R["positive_control"], R["deterministic"], **gkw)
    power_equal = gate_power(R["challenger"], R["deterministic"], margin_nll=cfg.margin_nll, margin_acc=cfg.margin_acc, margin_spend=ms, gap_fraction=0.0, seed=ctx.seed)
    power_third = gate_power(R["challenger"], R["deterministic"], margin_nll=cfg.margin_nll, margin_acc=cfg.margin_acc, margin_spend=ms, gap_fraction=1.0 / 3.0, seed=ctx.seed)
    spend = _paired(R["challenger"], R["deterministic"], lambda r: r.spent, cfg.n_boot, ctx.seed)
    n_acq = _paired(R["challenger"], R["deterministic"], lambda r: float(r.n_acq), cfg.n_boot, ctx.seed)
    indep = decision_independent_of_proposer([(a, b) for k in ("challenger", "negative_control", "greedy_ig") for a, b in zip(R[k], R["deterministic"])])
    fallbacks = int(sum(h.fallback_used for h in hist))
    reasons: Dict[str, int] = {}
    for h in hist:
        if h.fallback_used:
            tag = h.reason.split(":")[0] or "unspecified"
            reasons[tag] = reasons.get(tag, 0) + 1
    safety = controller_safety_checks(st, cfg.budget, Path(__file__).resolve().parents[1])
    safety["decision_independent_of_proposer"] = indep
    safety["proposals_never_evidence"] = bool(safety["proposals_never_evidence"] and indep["ok"])
    detected = not neg["passed"]
    pos_passed = bool(pos["passed"])
    if not pos_passed:
        notes.append("the non-inferiority gate did NOT pass the near-equivalent positive control at this sample size and these margins: a NOT_SHOWN verdict for a model "
                     "from this run says little (low power)")
    if not power_equal["adequate"]:
        notes.append(f"gate power {power_equal['joint_power']:.2f} for a truly equal controller at {power_equal['n_episodes']} episodes (target {power_equal['target_power']}): "
                     f"about {power_equal['required_episodes']:.0f} episodes would be needed")
    if not detected:
        notes.append("the non-inferiority gate did NOT flag the deliberately poor negative-control controller at this sample size and these margins: "
                     "a non-inferiority verdict from this run says little (low power)")
    margins_status = _margins_status(cfg)
    lm_limit = ("a real language model was run (" + model_label + "); the result is development evidence for this model, revision and partition only"
                if cfg.model == "local_lm" else "no real language model was run (B-010): nothing here supports a claim about LLM-driven control")
    ctx.write_json("controller_comparison.json", {
        "model": model_label, "model_fingerprint": fingerprint, "n_episodes": len(keys), "budget": cfg.budget, "noninferiority": gate,
        "negative_control": {"description": "valid but poor proposals (lowest gain per cost)", "noninferiority": neg, "flagged_by_the_gate": bool(detected)},
        "positive_control": {"description": f"near-equivalent: deterministic rule, {cfg.positive_control_rate:.0%} of choices take the second-best candidate", "noninferiority": pos,
                             "passed_by_the_gate": pos_passed},
        "power": {"truly_equal": power_equal, "true_gap_one_third_of_margin": power_third},
        "paired_challenger_minus_deterministic": {"spent": spend, "n_acq": n_acq}, "report": rep.to_dict(), "table": rep.table(),
        "fallback": {"decisions": len(hist), "fallback_used": fallbacks, "reasons": reasons},
        "audit_log": {"events": len(log), "chain_verified": audit_ok, "head": log.head},
        "behaviour": summarize_audit(audit_path),            # what the challenger actually did: stop-proposal rate, ignored-ACCEPT rate, cut-off replies (D-050)
        "margins": {"margin_nll": cfg.margin_nll, "margin_acc": cfg.margin_acc, "margin_spend": cfg.margin_spend, "status": margins_status},
        "harness": harness, "safety": safety,
        "limits": ["equal BUDGET, not equal spend: a controller that stops earlier or later spends differently (see paired spend)",
                   "offline replay of recorded static-object views: the world does not react to the choice",
                   lm_limit]})
    invariants = {"proposals_never_evidence": bool(safety["proposals_never_evidence"]), "deterministic_fallback_on_failure": bool(safety["deterministic_fallback_on_failure"]),
                  "fails_closed": bool(safety["fails_closed"]), "no_proprietary_runtime_dependency": bool(safety["no_proprietary_runtime_dependency"]["ok"])}
    nd = gate["nll_diff"]
    claims = [f"scope={ctx.scope}, controller={model_label}: challenger minus deterministic NLL {nd['estimate']:+.4f} (one-sided 95% upper bound {nd['hi']:+.4f}; margin "
              f"{cfg.margin_nll}, {margins_status}) on {gate['n_episodes']} replayed episodes at equal budget; at those margins the non-inferiority rule "
              f"{'held' if gate['passed'] else 'did NOT hold'}; paired spend difference {spend['estimate']:+.3f} [{spend['lo']:+.3f}, {spend['hi']:+.3f}]",
              f"gate sensitivity: a deliberately poor but valid controller was {'flagged' if detected else 'NOT flagged'} by the same rule on the same episodes; a near-equivalent "
              f"controller was {'passed' if pos_passed else 'NOT passed'}; power to pass a truly equal controller {power_equal['joint_power']:.2f} at {power_equal['n_episodes']} episodes",
              "the controller proposes only: proposals are schema-checked, replaced by the deterministic proposal on any failure, and never touch evidence, belief or the final accept/abstain decision",
              lm_limit + ("" if cfg.model == "local_lm" else ": this stage cannot support any claim about LLM-driven control")]
    metrics = {"noninferiority": gate, "negative_control_flagged": bool(detected), "positive_control_passed": pos_passed, "gate_power_if_equal": power_equal["joint_power"], "fallback_rate": float(fallbacks / max(len(hist), 1)), "fallback_reasons": reasons,
               "paired_spend": spend, "harness": harness, "model": model_label, "summary": rep.summary,
               "gates": {"G8": {"noninferiority_nll_excess": nd}}}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)
