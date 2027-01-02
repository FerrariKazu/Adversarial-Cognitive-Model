"""S9: the integrated system (gate G10) and the causal experimental engine (gate G9).

Part A - W7 on SIMULATED closed hypothesis spaces (``stage_causal``): identification, out-of-space detection, calibration check, and the executed
          invariants of the engine.  Nothing in it concerns a real system.

Part B - the whole perception -> evidence -> belief -> decision -> planning chain, exercised ONLY through the public inference API
          (``RHANSystem`` / ``Session``), on held-out DEV-eval sequences that the earlier stages never fitted anything on:

   planned               the system as shipped: the planner (information gain per cost; the controller PROPOSES, the validator and the deterministic
                         fallback guard it) chooses which offered view to take, stops when the W3 engine accepts; belief and decision come from W3
   conv_full_w3          the best conventional ACQUISITION rule (random or coverage sweep, chosen on DEV-fit selection sequences) under the same
                         cost/view cap, never stopping early, + the same W3 pooling
   conv_full_pipeline    the same acquisition + the best conventional POOLING rule (chosen and gain-fitted on DEV-fit by stage S4)
   conv_matched_w3       the same conventional acquisition re-run until it has taken exactly as many views as the planner took in THAT sequence
   conv_matched_pipeline (cost cap lifted so the count can always be met) + W3 pooling / + the conventional pooling rule

   Every arm replays the same sequence with the same free initial view and the same offered views (``ReplayWorld`` / the condition hash; the matched
   arms differ from the others only in the budget, which is what matching changes - the initial view's evidence id is compared instead).

   The planner stops as soon as the evidence engine accepts, so against the conventional arms that spend the whole cap the headline would confound
   WHEN to stop with WHAT to look at and how to pool.  The headline therefore compares at EQUAL NUMBER OF VIEWS per sequence:
       planned - conv_matched_pipeline   (headline, gate G10)    = acquisition effect + pooling effect
       planned - conv_matched_w3         acquisition effect (which views)
       conv_matched_w3 - conv_matched_pipeline   pooling effect (how the same evidence is combined)
   and the cost view (planned - conv_full_pipeline: equal CAP, unequal views) is reported next to it, with views and spend of every arm.

Executed checks of the integration itself (the invariants of gate G10 and the consistency checks behind them):
   end_to_end_reproducible     a freshly loaded system reproduces every audited quantity of the first episodes bit for bit
   provenance_chain_complete   each session's ledger verifies; only OBSERVED evidence is in it; one record per observation; model/encoder ids match
                               the run's artefacts; the system fingerprint equals the digests of THIS run's stages; plan() and forecast() leave
                               ledger and belief untouched; a faulty controller falls back and cannot change what the evidence says
   facade_matches_w5           the belief the API computes equals the belief the active-perception environment (stage S7's harness) computes
                               from the same acquisitions (an IntegrityError otherwise: the evaluation would not be about the deployed code)

``stage1b_conformance`` is now evaluated: the project Stage 1B schema (stage1b-v1) and bundled fixtures are checked by ``run_conformance()``.
Every number is a smoke/development measurement of an UNVALIDATED pipeline; the TEST partition is never read here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..active_perception import Action, Budget, FixedSweepPolicy, OfflineReplayEnvironment, Policy, PolicyView, RandomPolicy
from ..api.pipeline import RHANSystem
from ..api.replay import DriveResult, ReplayWorld, drive
from ..controller import GuardedController, ScriptedModel, TextPromptController
from ..core.errors import IntegrityError, StageBlocked
from ..core.provenance import Provenance
from ..core.seed import derive_seed
from ..evaluation.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from ..evidence import IntegratorConfig
from ..evidence.stage1b_compat import run_conformance as _stage1b_conformance
from ..evidence.integrator import baseline_belief
from ..reliability.metrics import softmax
from .common import ci_dict, cluster_bootstrap_stat
from .configs import IntegratedConfig
from .context import StageContext, StageOutcome, StageStatus
from .reader import RunReader
from .stage_active import ReplaySetup, build_replay_setup, faulty_script
from .stage_causal import run_causal_study

ACCEPTING = ("ACCEPT", "RETAIN", "REVISE")
CONVENTIONAL_ACQUISITIONS = ("random", "fixed_sweep")
BELIEF_TOLERANCE = 1e-6                     # the API's belief vs the W5 environment's belief over identical acquisitions (observed: ~1e-16)
UNCAPPED_COST = 1e9                         # matched-view arms: the number of views is the budget, the cost cap is lifted
HEADLINE = "equal_views__planned_minus_conv_matched_pipeline"
ACQ_EFFECT = "equal_views__planned_minus_conv_matched_w3"
POOL_EFFECT = "equal_views__conv_matched_w3_minus_conv_matched_pipeline"
COST_VIEW = "equal_cap__planned_minus_conv_full_pipeline"
WM_VS_GREEDY = "world_model_planner_minus_greedy_planner"


# ------------------------------------------------------------------------------------------------------------------ small helpers
def nll_of(p: np.ndarray, label: int) -> float:
    return float(-np.log(max(float(p[label]), 1e-12)))


def conventional_belief(dr: DriveResult, rule: str, gain: float, n_classes: int) -> np.ndarray:
    """softmax(gain * log of the conventional rule's pooled distribution) over the SAME evidence records the API used (S4's definition)."""
    z = np.log(np.clip(baseline_belief(rule, dr.session.ledger.evidence_records(), n_classes, IntegratorConfig()), 1e-300, 1.0))
    return softmax((gain * z)[None, :])[0]


def risk_at_fraction(conf: np.ndarray, wrong: np.ndarray, frac: float) -> float:
    """Error rate among the ceil(frac * n) most confident items (stable order for ties)."""
    n = len(conf)
    if n == 0 or frac <= 0:
        return float("nan")
    m = max(1, int(math.ceil(frac * n - 1e-12)))
    return float(np.asarray(wrong, float)[np.argsort(-np.asarray(conf), kind="stable")[:m]].mean())


def risk_coverage_table(conf: np.ndarray, wrong: np.ndarray, points: int = 10) -> List[Dict[str, float]]:
    order = np.argsort(-np.asarray(conf), kind="stable")
    w = np.asarray(wrong, float)[order]
    cum = np.cumsum(w) / np.arange(1, len(w) + 1)
    ks = sorted(set(int(k) for k in np.linspace(1, len(w), min(points, len(w)))))
    return [{"coverage": k / len(w), "risk": float(cum[k - 1])} for k in ks]


class _ReplayPolicy(Policy):
    """Take exactly the given candidate ids in order (used to show that the decision depends on the EVIDENCE only, not on who chose the views)."""
    name = "replay-script"

    def __init__(self, cids: Sequence[int]):
        self._cids = [int(c) for c in cids]
        self._i = 0

    def start_episode(self, episode_key: str) -> None:
        super().start_episode(episode_key)
        self._i = 0

    def act(self, view: PolicyView) -> Action:
        if self._i >= len(self._cids):
            return Action.stop("script exhausted")
        cid = self._cids[self._i]
        self._i += 1
        if cid not in {c.cid for c in view.candidates}:
            raise IntegrityError(f"replay script asks for view {cid}, which is not on offer")
        return Action.observe(cid, "replay")


def _conv_policy(name: str, seed: int) -> Policy:
    return RandomPolicy(seed) if name == "random" else FixedSweepPolicy()


@dataclass
class Episode:
    key: str
    label: int
    p: np.ndarray
    n_obs: int
    spent: float
    decision: Optional[str]
    stop: str
    cids: List[int]

    @property
    def nll(self) -> float:
        return nll_of(self.p, self.label)

    @property
    def correct(self) -> bool:
        return int(np.argmax(self.p)) == self.label

    def row(self) -> Dict[str, Any]:
        return {"key": self.key, "label": self.label, "top": int(np.argmax(self.p)), "p_top": float(self.p.max()), "nll": self.nll, "n_obs": self.n_obs,
                "spent": self.spent, "decision": self.decision, "stop": self.stop, "cids": self.cids}


def _episode(key: str, dr: DriveResult, p: Optional[np.ndarray] = None, with_decision: bool = True) -> Episode:
    return Episode(key, dr.label, dr.belief if p is None else p, dr.n_obs, dr.spent, dr.decision.decision.value if with_decision else None, dr.stop_reason,
                   list(dr.cids))


# ------------------------------------------------------------------------------------------------------------------ probes of the API's authority rules
def authority_probe(system: RHANSystem, mkworld: Callable[..., ReplayWorld], key: str, ep_seed: int) -> Dict[str, Any]:
    """plan() and forecast() are proposals/predictions: they must leave the ledger and the belief exactly as they were."""
    world = mkworld(key, ep_seed)
    s = system.session(f"{key}/authority")
    r0 = world.initial()
    s.observe(r0.features, frame_id=r0.frame_id, camera=r0.camera, visibility=r0.visibility, quality=r0.quality, cid=-1, cost=0.0,
              budget_remaining=len(world.offered()))
    state = lambda: (len(s.ledger), s.ledger.head, s.snapshot.belief_hash, len(s.engine.history), s.n_observations)
    out: Dict[str, Any] = {}
    before = state()
    offered = world.offered()
    p = s.plan(offered, remaining_cost=world.remaining_cost, remaining_steps=world.remaining_steps)
    after_plan = state()
    out["plan_leaves_ledger_and_belief_unchanged"] = before == after_plan
    out["plan_is_inferred"] = p.provenance == Provenance.INFERRED
    out["plan_choice_was_on_offer"] = p.kind == "stop" or p.cid in {o.cid for o in offered}
    if system.annotator is not None:
        cams = [o.camera for o in offered if o.camera is not None][:2]
        if cams:
            f = s.forecast(cams, [o.frame_id for o in offered if o.camera is not None][:len(cams)])
            tr = s.trace()
            out["forecast_is_predicted"] = f.provenance == Provenance.PREDICTED
            out["forecast_leaves_ledger_and_belief_unchanged"] = state() == after_plan
            out["forecast_recorded_in_the_trace_not_the_ledger"] = bool(len(tr["forecasts"]) == 1 and all(e["provenance"] == "OBSERVED" for e in tr["evidence"]))
    else:
        out["forecast"] = "not evaluated: no world model is loaded for this run"
    out["ok"] = all(v for v in out.values() if isinstance(v, bool))
    return out


def fallback_probe(root: Path, ref_system: RHANSystem, mkworld: Callable[..., ReplayWorld], key: str, ep_seed: int, seed: int) -> Dict[str, Any]:
    """A controller that fails in every way it can: the episode still completes with valid choices, the fallback is used, the ledger verifies,
    and replaying the SAME views through the normal system gives the same belief and the same decision (the controller cannot change the evidence)."""
    faulty = RHANSystem.from_run(root, controller_factory=lambda: GuardedController(TextPromptController(ScriptedModel(faulty_script(), name="faulty-script"))), seed=seed)
    fr = drive(faulty, mkworld(key, ep_seed), "plan", session_id=f"{key}/faulty")
    again = drive(ref_system, mkworld(key, ep_seed), _ReplayPolicy(fr.cids), session_id=f"{key}/faulty-replayed")
    used = [p for p in fr.session.proposals if p["fallback_used"]]
    out = {"episode_completed": True, "n_proposals": len(fr.session.proposals), "n_fallbacks": len(used), "fallback_used_at_least_once": bool(used),
           "ledger_verifies": bool(fr.session.ledger.verify().ok), "one_record_per_observation": len(fr.session.ledger.evidence_records()) == fr.n_obs,
           "same_views_same_belief": fr.decision.belief_hash == again.decision.belief_hash,
           "same_views_same_decision": fr.decision.decision == again.decision.decision}
    out["ok"] = bool(out["fallback_used_at_least_once"] and out["ledger_verifies"] and out["one_record_per_observation"] and out["same_views_same_belief"]
                     and out["same_views_same_decision"])
    return out


def chain_checks(system: RHANSystem, dr: DriveResult, expected_stage_digests: Dict[str, str], encoder_id: str) -> Dict[str, bool]:
    s = dr.session
    tr = s.trace()
    ids = {e["evidence_id"] for e in tr["evidence"]}
    recs = s.ledger.evidence_records()
    fp = system.fingerprint_
    return {"ledger_verifies": bool(tr["ledger"]["verified"]),
            "history_reconstructs_from_ledger": bool(tr["history_reconstructs_from_ledger"]),
            "only_observed_evidence": all(e["provenance"] == Provenance.OBSERVED.value for e in tr["evidence"]) and all(r.provenance == Provenance.OBSERVED for r in recs),
            "one_record_per_observation": len(tr["evidence"]) == dr.n_obs,
            "records_carry_the_runs_model_and_encoder": all(e["model_id"] == fp["model_id"] and e["encoder_id"] == encoder_id for e in tr["evidence"]),
            "snapshots_cite_only_ledger_evidence": all(set(h.evidence_ids) <= ids for h in s.engine.history),
            "decision_is_the_last_snapshots": bool(dr.decision.belief_hash == s.engine.history[-1].belief_hash),
            "fingerprint_equals_this_runs_stage_digests": all(fp["stages"].get(k) == v for k, v in expected_stage_digests.items())}


# ------------------------------------------------------------------------------------------------------------------ Part B
def evaluate_integrated(ctx: StageContext, cfg: IntegratedConfig, system: RHANSystem, st: ReplaySetup, notes: List[str]) -> Dict[str, Any]:
    root = ctx.layout.root
    rd = RunReader(root)
    _, meta = rd.data_meta()
    encoder_id = meta["encoder_id"] or "unknown"
    budget = Budget(cfg.budget, cfg.max_views - 1)
    ep_seed = lambda key: int(derive_seed("s9-episode", ctx.seed, key) % (2 ** 31))
    mkworld = lambda key, seed, bud=None: ReplayWorld(OfflineReplayEnvironment(st.pools[key], st.score_fn, st.space_id, st.n_classes, bud or budget,
                                                                               dependence=st.dep, integ_cfg=st.icfg), seed, key)
    d4 = ctx.read_json("S4", "integration_dev.json")["integration"]
    conv_rule = d4["best_conventional_baseline_chosen_on_dev_fit"]
    conv_gain = float(d4["gains_fitted_on_dev_fit"][conv_rule])
    C = st.n_classes

    # ---- the conventional ACQUISITION rule is chosen on DEV-fit selection sequences only (never on the evaluation sequences) ----
    sel: Dict[str, float] = {}
    for acq in CONVENTIONAL_ACQUISITIONS:
        vals = []
        for key in st.select_keys:
            d = drive(system, mkworld(key, ep_seed(key)), _conv_policy(acq, ctx.seed), session_id=f"{key}/sel-{acq}")
            vals.append(nll_of(conventional_belief(d, conv_rule, conv_gain, C), d.label))
        if vals:
            sel[acq] = float(np.mean(vals))
    if sel:
        conv_acq = min(sel, key=lambda a: (sel[a], a))
    else:
        conv_acq = "random"
        notes.append("no DEV-fit selection sequences: the conventional acquisition rule defaults to 'random' (not selected from data)")

    # ---- the evaluation episodes ----
    keys = list(st.eval_keys)
    wm = None
    if system.world is not None and system.obs is not None:
        wm = RHANSystem.from_run(root, planner="world_model", seed=ctx.seed)
    names = ["planned", "conv_full_w3", "conv_full_pipeline", "conv_matched_w3", "conv_matched_pipeline"] + (["planned_world_model"] if wm is not None else [])
    arms: Dict[str, List[Episode]] = {n: [] for n in names}
    drives: Dict[str, List[DriveResult]] = {"planned": [], "conv_full": [], "conv_matched": []}
    max_diff, over_budget, unequal = 0.0, False, []
    for key in keys:
        sd = ep_seed(key)
        dp = drive(system, mkworld(key, sd), "plan", session_id=f"{key}/planned")
        dc = drive(system, mkworld(key, sd), _conv_policy(conv_acq, ctx.seed), session_id=f"{key}/{conv_acq}-full")
        # equal observation count: the conventional acquisition takes as many views as the planner used (cost cap lifted so that the count can always be met)
        dm = drive(system, mkworld(key, sd, Budget(UNCAPPED_COST, dp.n_obs - 1)), _conv_policy(conv_acq, ctx.seed), session_id=f"{key}/{conv_acq}-matched")
        if dp.condition_hash != dc.condition_hash or dp.initial_view_id != dm.initial_view_id or dm.n_obs != dp.n_obs or dm.label != dp.label:
            unequal.append(key)
        arms["planned"].append(_episode(key, dp))
        arms["conv_full_w3"].append(_episode(key, dc))
        arms["conv_full_pipeline"].append(_episode(key, dc, conventional_belief(dc, conv_rule, conv_gain, C), with_decision=False))
        arms["conv_matched_w3"].append(_episode(key, dm))
        arms["conv_matched_pipeline"].append(_episode(key, dm, conventional_belief(dm, conv_rule, conv_gain, C), with_decision=False))
        drives["planned"].append(dp)
        drives["conv_full"].append(dc)
        drives["conv_matched"].append(dm)
        used = [dp, dc, dm]
        if wm is not None:
            dw = drive(wm, mkworld(key, sd), "plan", session_id=f"{key}/planned-wm")
            if dw.condition_hash != dp.condition_hash:
                unequal.append(key)
            arms["planned_world_model"].append(_episode(key, dw))
            used.append(dw)
        for d in used:
            max_diff = max(max_diff, d.max_belief_diff_vs_w5)
        over_budget |= any(d.spent > cfg.budget + 1e-9 or d.n_obs > cfg.max_views for d in used if d is not dm)
    if unequal:
        raise IntegrityError(f"arms did not replay identical conditions for {sorted(set(unequal))}: the comparison would not be about the systems")
    if over_budget:
        raise IntegrityError("an episode exceeded the budget cap (cost or number of views)")
    if max_diff > BELIEF_TOLERANCE:
        raise IntegrityError(f"the inference API's belief differs from the active-perception environment's by {max_diff:.3e} (> {BELIEF_TOLERANCE:g}) over identical "
                             f"acquisitions: the evaluation harness would not be measuring the deployed code")

    # ---- metrics (cluster = sequence; one episode per sequence) ----
    clusters = np.array(keys)
    A = lambda name, f: np.array([f(e) for e in arms[name]], float)
    ci = lambda v: ci_dict(cluster_bootstrap_ci(v, clusters, n_boot=cfg.n_boot, seed=ctx.seed))
    paired = lambda a, b: ci_dict(paired_cluster_bootstrap_diff(a, b, clusters, n_boot=cfg.n_boot, seed=ctx.seed))
    nll = {n: A(n, lambda e: e.nll) for n in arms}
    acc = {n: A(n, lambda e: float(e.correct)) for n in arms}
    summary = {n: {"nll": ci(nll[n]), "accuracy": ci(acc[n]), "n_obs": ci(A(n, lambda e: e.n_obs)), "spent": ci(A(n, lambda e: e.spent))} for n in arms}
    both = lambda a, b: {"nll": paired(nll[a], nll[b]), "accuracy": paired(acc[a], acc[b])}
    contrasts: Dict[str, Any] = {HEADLINE: both("planned", "conv_matched_pipeline"), ACQ_EFFECT: both("planned", "conv_matched_w3"),
                                POOL_EFFECT: both("conv_matched_w3", "conv_matched_pipeline"), COST_VIEW: both("planned", "conv_full_pipeline")}
    if wm is not None:
        contrasts[WM_VS_GREEDY] = both("planned_world_model", "planned")
    accepted = np.array([e.decision in ACCEPTING for e in arms["planned"]], int)
    wrong = np.array([not e.correct for e in arms["planned"]], int)
    p_top = A("planned", lambda e: float(e.p.max()))
    risk_fn = lambda a, w: float((a * w).sum() / a.sum()) if a.sum() else float("nan")
    risk = ci_dict(cluster_bootstrap_stat(risk_fn, [accepted, wrong], clusters, n_boot=cfg.n_boot, seed=ctx.seed)) if accepted.sum() else None
    coverage = float(accepted.mean())
    conv_conf = A("conv_matched_pipeline", lambda e: float(e.p.max()))
    conv_wrong = np.array([not e.correct for e in arms["conv_matched_pipeline"]], int)
    conv_risk = (ci_dict(cluster_bootstrap_stat(lambda c, w: risk_at_fraction(c, w, coverage), [conv_conf, conv_wrong], clusters, n_boot=cfg.n_boot, seed=ctx.seed))
                 if accepted.sum() else None)
    decisions: Dict[str, int] = {}
    for e in arms["planned"]:
        decisions[e.decision or "none"] = decisions.get(e.decision or "none", 0) + 1

    # ---- reproducibility: a FRESHLY loaded system, the first few episodes, every audited quantity ----
    n_rep = min(cfg.repro_sequences, len(keys))
    fresh = RHANSystem.from_run(root, seed=ctx.seed)
    same_identity = fresh.describe()["fingerprint"] == system.describe()["fingerprint"]
    rep_digests = []
    for k, key in enumerate(keys[:n_rep]):
        dr2 = drive(fresh, mkworld(key, ep_seed(key)), "plan", session_id=f"{key}/planned")
        rep_digests.append({"key": key, "first": drives["planned"][k].trace_digest(), "second": dr2.trace_digest(), "same": drives["planned"][k].trace_digest() == dr2.trace_digest()})
    reproducible = bool(n_rep >= 1 and same_identity and all(r["same"] for r in rep_digests))

    # ---- provenance chain over every session of the main comparison, plus the authority probes ----
    stage_digests = {s: ctx.layout.digest_of(s) for s in ("S0", system.which, "S3", "S4", "S5", "S7") if ctx.layout.digest_of(s)}
    chains = [{"session": d.session.id, **chain_checks(system, d, stage_digests, encoder_id)} for d in drives["planned"] + drives["conv_full"] + drives["conv_matched"]]
    chain_ok = all(all(v for k, v in c.items() if k != "session") for c in chains)
    authority = authority_probe(system, mkworld, keys[0], ep_seed(keys[0]))
    fallback = fallback_probe(root, system, mkworld, keys[0], ep_seed(keys[0]), ctx.seed)
    provenance_complete = bool(chain_ok and authority["ok"] and fallback["ok"])

    # ---- traces of the first planned episodes (audit examples; every number in them can be recomputed from the ledger) ----
    for d in drives["planned"][:3]:
        ctx.write_json(f"traces/{d.session.id.replace('/', '__')}.json", d.session.trace())

    gates = {"paired_nll_vs_best_conventional_baseline": contrasts[HEADLINE]["nll"]}
    if risk is not None:
        gates["selective_risk_at_target_coverage"] = risk
    table = [{"key": a.key, "label": a.label, **{f"{n}": arms[n][i].row() for n in arms}} for i, a in enumerate(arms["planned"])]
    pool_txt = f"conventional pooling '{conv_rule}' (S4's best on DEV-fit; gain {conv_gain:.4f}), belief = softmax(gain * log pooled)"
    detail = {"arms": {"planned": "planner (info gain per cost, stops when the W3 engine accepts) + W3 pooling + W3 decision rule, through the inference API",
                       "conv_full_w3": f"conventional acquisition '{conv_acq}' (selected on DEV-fit), same cost/view cap, no early stop, + W3 pooling",
                       "conv_full_pipeline": f"as conv_full_w3 + {pool_txt}",
                       "conv_matched_w3": f"'{conv_acq}' acquisition for exactly as many views as 'planned' took in the same sequence (cost cap lifted) + W3 pooling",
                       "conv_matched_pipeline": f"as conv_matched_w3 + {pool_txt}",
                       **({"planned_world_model": "as 'planned' with the world-model-aware ranker (trust prior fitted on CALIB)"} if wm is not None else {})},
              "contrast_keys": {HEADLINE: "headline (gate G10): same number of views per sequence; negative = integrated system better",
                                ACQ_EFFECT: "which views (planner vs the conventional acquisition), same W3 pooling", POOL_EFFECT: "how the same views are combined (W3 vs conventional)",
                                COST_VIEW: "same cost cap, NOT the same number of views: the planner usually stops earlier; read with the n_obs/spent summaries",
                                **({WM_VS_GREEDY: "world-model-aware ranker vs the greedy information-gain ranker (both stop on ACCEPT)"} if wm is not None else {})},
              "conventional_acquisition_selection_mean_nll_on_dev_fit": sel, "conventional_acquisition": conv_acq, "conventional_pooling": conv_rule, "conventional_gain": conv_gain,
              "conditions": {"n_sequences": len(keys), "budget_cost_cap": cfg.budget, "max_views_including_initial": cfg.max_views, "cost_rule": "1.0 + 0.5 x pose distance from the current pose",
                             "initial_view": "free, identical for every arm (same seed and sequence)", "partition": "S4 DEV-eval half; never seen by S4's fitting, S7's selection or this stage's selection"},
              "summary": summary, "contrasts": contrasts, "decisions_of_planned": decisions,
              "selective": {"coverage_of_accepted_decisions": coverage, "risk_among_accepted": risk, "conventional_pipeline_risk_at_the_same_coverage": conv_risk,
                            "risk_coverage_planned": risk_coverage_table(p_top, wrong), "risk_coverage_conventional": risk_coverage_table(conv_conf, conv_wrong),
                            "note": "the target coverage of gate G10 is preregistered at spec freeze; here the realised coverage of the W3 rule is reported"},
              "episodes": table}
    ctx.write_json("system_eval.json", detail)
    checks = {"max_abs_belief_difference_api_vs_w5_environment": max_diff, "belief_tolerance": BELIEF_TOLERANCE, "reproducibility": {"same_system_identity": same_identity, "episodes": rep_digests},
              "provenance_chains": chains, "authority_probe": authority, "fallback_probe": fallback}
    _s1b = bool(_stage1b_conformance())
    return {"gates": gates, "invariants": {"end_to_end_reproducible": reproducible, "provenance_chain_complete": provenance_complete,
                                           "facade_matches_w5_environment": bool(max_diff <= BELIEF_TOLERANCE), "stage1b_conformance": _s1b}, "checks": checks, "summary": summary, "contrasts": contrasts, "decisions": decisions,
            "coverage": coverage, "risk": risk, "conv_acq": conv_acq, "conv_rule": conv_rule, "n_sequences": len(keys), "world_model_arm": wm is not None}


# ------------------------------------------------------------------------------------------------------------------ the stage
def run_s9(ctx: StageContext) -> StageOutcome:
    cfg: IntegratedConfig = ctx.cfg                                           # type: ignore[assignment]
    rd = RunReader(ctx.layout.root)
    classes, _ = rd.data_meta()
    notes: List[str] = []
    claims: List[str] = []

    # ---- Part A: W7 (simulated closed spaces) ----
    study = run_causal_study(ctx.dir / "_work" / "cee", ctx.dir / "demo", ctx.seed, cfg.cee_runs, cfg.cee_calibration_runs, cfg.n_boot, classes,
                             coverage_first=cfg.cee_coverage_first, samples_per_experiment=cfg.cee_samples_per_experiment,
                             outside=cfg.cee_outside_cases)
    ctx.write_json("causal_study.json", {"metrics": study.metrics, "invariants": study.invariants, "details": study.details, "gate_metrics": study.gates})

    # ---- Part B: the integrated system through the public API ----
    system = RHANSystem.from_run(ctx.layout.root, seed=ctx.seed)
    if system.obs is None:
        raise StageBlocked("S9 needs the planner: stage S7 must be DONE in the head's feature space (the API reports: " + "; ".join(system.limitations) + ")")
    st = build_replay_setup(ctx, system.which, cfg.system_sequences, max(4, cfg.system_sequences // 2))
    notes += st.notes
    res = evaluate_integrated(ctx, cfg, system, st, notes)
    ctx.write_json("checks.json", {**res["checks"], "causal_invariants": study.invariants,
                                   "stage1b_conformance": bool(res["invariants"].get("stage1b_conformance", False))})

    c = res["contrasts"]
    head, acq_eff, pool_eff, cost_view = (c[k]["nll"] for k in (HEADLINE, ACQ_EFFECT, POOL_EFFECT, COST_VIEW))
    summ = res["summary"]
    n = res["n_sequences"]
    fmt = lambda v: f"{v['estimate']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
    claims += study.claims
    claims += [f"scope={ctx.scope} (development data, UNVALIDATED pipeline, {n} sequences), EQUAL NUMBER OF VIEWS per sequence "
               f"(mean {summ['planned']['n_obs']['estimate']:.2f}): paired NLL of the integrated system minus the conventional pipeline "
               f"('{res['conv_acq']}' acquisition + '{res['conv_rule']}' pooling) = {fmt(head)} (negative = integrated better); acquisition effect {fmt(acq_eff)}, "
               f"pooling effect {fmt(pool_eff)}",
               f"cost view (same cap, NOT the same views): planned used {summ['planned']['n_obs']['estimate']:.2f} views / cost {summ['planned']['spent']['estimate']:.2f}, "
               f"the conventional arms {summ['conv_full_pipeline']['n_obs']['estimate']:.2f} views / cost {summ['conv_full_pipeline']['spent']['estimate']:.2f}; "
               f"paired NLL planned - conventional pipeline = {fmt(cost_view)}",
               f"the API's belief equals the active-perception environment's to within {res['checks']['max_abs_belief_difference_api_vs_w5_environment']:.1e} over every acquisition of "
               f"every episode, so the stage-level evaluations (S4, S7, S8) describe the deployed code"]
    if res["risk"] is not None:
        claims.append(f"integrated decisions: ACCEPT-type coverage {res['coverage']:.2f}, error rate among them {res['risk']['estimate']:.3f} [{res['risk']['lo']:.3f}, {res['risk']['hi']:.3f}] "
                      f"(measurement at the rule's realised coverage; the gate's target coverage is preregistered at freeze)")
    notes += study.notes
    notes += ["Part B uses the S4 DEV-eval half only; the sealed TEST partition is never read by this stage: a final-test evaluation re-runs this code on TEST under a vault look token",
              "the conventional acquisition rule and the conventional pooling rule (with its gain) were both chosen on DEV-fit data; the integrated system's pooling gain, dependence "
              "model and decision thresholds were fitted on DEV-fit/CALIB by S4",
              "the planner arm stops when the engine accepts, so the headline contrast is made at EQUAL NUMBER OF VIEWS (conventional arms re-run for exactly the planner's "
              "view count per sequence, cost cap lifted: they may spend more than the cap); the equal-cap contrast with views and spend of every arm is reported next to it",
              "stage1b_conformance (gate G10): evaluated against the project Stage 1B schema (stage1b-v1) and bundled fixtures (see rhan/evidence/stage1b_compat.py)"]
    if not res["world_model_arm"]:
        notes.append("no world-model planner arm: S5/S7 are not both usable in the head's feature space")
    metrics = {"gates": {"G9": study.gates, "G10": res["gates"]}, "causal": {"identification_pooled": study.metrics["identification"]["pooled_identification_rate"],
                                                                              "out_of_space_pooled_budget": study.metrics["out_of_space"]["pooled_budget"],
                                                                              "out_of_space_pooled_high_data": study.metrics["out_of_space"]["pooled_high_data"],
                                                                              "calibration_max_abs_z": study.metrics["calibration"]["max_abs_z"]},
               "system": {"n_sequences": n, "summary": res["summary"], "contrasts": res["contrasts"], "decisions_of_planned": res["decisions"],
                          "coverage": res["coverage"], "risk_among_accepted": res["risk"], "conventional_acquisition": res["conv_acq"], "conventional_pooling": res["conv_rule"]},
               "max_abs_belief_difference_api_vs_w5_environment": res["checks"]["max_abs_belief_difference_api_vs_w5_environment"]}
    inv = {**study.invariants, **res["invariants"]}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, inv)
