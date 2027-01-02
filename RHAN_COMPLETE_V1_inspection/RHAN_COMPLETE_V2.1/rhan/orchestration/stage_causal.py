"""S9, part A: the W7 causal experimental engine on SIMULATED closed hypothesis spaces - the evidence behind gate G9.

Everything here is a simulation: truths are structural causal models inside a sandbox the engine cannot see, outcomes come from a SIMULATED
executor, and every conclusion is scoped to the closed hypothesis space it was drawn in.  Nothing here says anything about a real system.

Measured (each with a Wilson interval over independent runs):
  identification_rate          correct identification inside the space within the experiment budget (planner = exact expected information gain)
  out_of_space_detection_rate  a truth that is NOT in the space (latent confounder; collider) is flagged ``out_of_space`` under the SAME budget
  calibration_abs_z            |z| of observed vs posterior-predicted wrong identifications, truth drawn from the prior (simulation-based calibration)
  strategy comparison          the planner vs random / observational-only / fixed-order, same truths, same candidates, same budget, common random numbers

Executed (not merely asserted) invariants of the engine, each with the counter-case that shows the check can fail:
  observation_cannot_separate_equivalent_hypotheses, outcomes_only_from_executors, real_system_needs_approval, audit_log_replays,
  claims_scoped_to_closed_space.

No threshold appears here: a rate or |z| is reported, never compared with a bar.  Gate verdicts belong to the gate machinery, with frozen specs.
"""
from __future__ import annotations

import dataclasses
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..api.records import RecordFactory
from ..causal import (SCM, Approval, Budget, CausalLog, CEEEngine, ExecutorInterface, Experiment, Outcome, RealWorldExecutor, SimulatorExecutor, do,
                      expected_information_gain, identifiability_report, noisy_copy, observe, root, table, three_variable_family, two_variable_family, verify_claim)
from ..causal.evaluate import STRATEGIES, calibration_study, calibration_z, compare_strategies, wilson
from ..core.errors import ApprovalRequired, ConfigError, IntegrityError, ProvenanceError
from ..core.provenance import Provenance, ReliabilityStatus
from ..core.seed import derive_seed
from ..core.types import ClassSpace
from ..ledger.ledger import _entry_hash
from ..simulator.causal_sandbox import CausalSandbox


# ------------------------------------------------------------------------------------------------------------------ the testbed
@dataclass(frozen=True)
class Family:
    name: str
    space: Tuple[SCM, ...]                       # the closed hypothesis space the engine reasons in
    candidates: Tuple[Experiment, ...]
    budget: Budget
    high_data: Tuple[Experiment, ...]            # a fixed, data-rich protocol used for the out-of-space power check


@dataclass(frozen=True)
class OutsideCase:
    name: str
    family: Family                               # the space the engine is given ...
    truth: SCM                                   # ... and a truth that is not in it


def families() -> Tuple[Family, Family]:
    two = tuple(two_variable_family())
    three = tuple(three_variable_family())
    f2 = Family("two_variable", two, (observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2)), Budget(max_cost=12),
                (observe(200), do("X", 1, 200), do("Y", 1, 200)))
    f3 = Family("three_variable", three, (observe(10, 1), do("X", 1, 10, 2), do("Y", 1, 10, 2), do("Z", 1, 10, 2)), Budget(max_cost=16),
                (observe(200), do("X", 1, 200), do("Y", 1, 200), do("Z", 1, 200)))
    return f2, f3


def outside_cases() -> Tuple[OutsideCase, OutsideCase]:
    """The two STRUCTURAL cases the default gate measures.  The coverage-first protocol was designed while looking at these."""
    f2, f3 = families()
    no_latent = Family("two_variable_without_latent", f2.space[:2], f2.candidates, f2.budget, f2.high_data)
    collider = three_variable_family(with_collider=True)[3]
    return (OutsideCase("latent_confounder_outside_a_space_without_latents", no_latent, f2.space[2]),
            OutsideCase("collider_outside_the_chain_class", f3, collider))


def outside_cases_heldout() -> Tuple[OutsideCase, ...]:
    """Cases NOT used to design the coverage-first protocol.  Wrong noise level, not wrong structure.  Not part of the default gate."""
    f2, f3 = families()
    no_latent = Family("two_variable_without_latent", f2.space[:2], f2.candidates, f2.budget, f2.high_data)
    strong_two = SCM("X->Y (strong)", [root("X"), noisy_copy("Y", "X", 0.05)], "strong X causes Y")
    strong_latent = SCM("X<-U->Y (strong)", [root("U", latent=True), noisy_copy("X", "U", 0.05), noisy_copy("Y", "U", 0.05)], "strong latent common cause")
    strong_three = SCM("X->Y->Z (strong)", [root("X"), noisy_copy("Y", "X", 0.05), noisy_copy("Z", "Y", 0.05)], "strong chain")
    asym_latent = SCM("X<-U->Y (asymmetric)", [root("U", latent=True), noisy_copy("X", "U", 0.35), noisy_copy("Y", "U", 0.05)], "asymmetric latent common cause")
    return (OutsideCase("strong_effect_outside_fixed_delta", no_latent, strong_two),
            OutsideCase("strong_latent_outside_fixed_delta", no_latent, strong_latent),
            OutsideCase("strong_chain_outside_fixed_eps", f3, strong_three),
            OutsideCase("asymmetric_latent_outside_fixed_eps", no_latent, asym_latent))


def with_samples(f: Family, n: int) -> Family:
    """The same family with ``n`` samples per in-budget experiment (costs unchanged; the data-rich protocol is left as it is)."""
    return dataclasses.replace(f, candidates=tuple(dataclasses.replace(e, n=int(n)) for e in f.candidates))


class _FakeRealExecutor(ExecutorInterface):
    """TEST DOUBLE ONLY, never registered anywhere: it pretends to be an executor on a REAL system (provenance OBSERVED) so that the approval path
    can be exercised without any physical intervention.  The shipped ``RealWorldExecutor`` is an interface stub that implements nothing."""
    provenance = Provenance.OBSERVED

    def __init__(self, truth: SCM, seed: int = 0):
        self.id, self._truth, self.seed = "fake-real-test-double", truth, seed

    def run(self, experiment: Experiment, index: int) -> Outcome:
        counts = self._truth.sample_counts(experiment.do_dict(), experiment.n, np.random.default_rng(1000 + index + self.seed))
        return Outcome(experiment.eid, experiment.do, experiment.n, tuple(int(c) for c in counts), self.provenance, self.id, 0, index)

    def observed(self) -> Tuple[str, ...]:
        return self._truth.observed


def _ci(k: int, n: int) -> Dict[str, float]:
    lo, hi = wilson(int(k), int(n))
    return {"estimate": (k / n) if n else float("nan"), "lo": lo, "hi": hi, "n_clusters": int(n), "level": 0.95}


def _seed(base: int, *parts: Any) -> int:
    return int(derive_seed("s9-cee", base, *parts) % (2 ** 31))


# ------------------------------------------------------------------------------------------------------------------ measurements
def identification(fams: Sequence[Family], runs: int, n_boot: int, seed: int, coverage_first: bool = False) -> Dict[str, Any]:
    """Planner vs baselines inside each space: same truths, candidates, budget, conclusion rule and executor seeds."""
    out: Dict[str, Any] = {"families": {}}
    k = n = 0
    for f in fams:
        cmp = compare_strategies(f.space, f.candidates, STRATEGIES, n_runs=runs, budget=f.budget, seed=_seed(seed, f.name), coverage_first=coverage_first)
        summ = cmp.summary()
        paired = {b: cmp.paired("eig", b, n_boot=n_boot, seed=seed).to_dict() for b in STRATEGIES if b != "eig"}
        eig = cmp.of("eig")
        out["families"][f.name] = {"conditions_hash": cmp.conditions, "n_runs_per_truth": runs, "n_truths": len(f.space), "summary": summ,
                                   "paired_log_loss_eig_minus": paired, "eig_correct": _ci(sum(r.correct for r in eig), len(eig)),
                                   "eig_identified": _ci(sum(r.kind == "identified" for r in eig), len(eig)),
                                   "eig_error_among_identified": _ci(sum(r.kind == "identified" and not r.correct for r in eig),
                                                                     sum(r.kind == "identified" for r in eig))}
        k += sum(r.correct for r in eig)
        n += len(eig)
    out["pooled_identification_rate"] = _ci(k, n)
    return out


Z_CAP = 1e6          # a resample whose posterior was certain and wrong has an infinite z; it is reported as this finite, threshold-exceeding value


def calibration(fams: Sequence[Family], runs: int, seed: int, n_boot: int = 300, coverage_first: bool = False) -> Dict[str, Any]:
    """Simulation-based calibration per family, and ``max_abs_z`` over families WITH a percentile-bootstrap interval (resampling identified runs within each
    family, then taking the max over families again): a gate must compare the conservative bound of an interval to its threshold, not a bare point value."""
    res: Dict[str, Any] = {"families": {}}
    zs: List[float] = []
    records: List[Any] = []
    for f in fams:
        c = calibration_study(f.space, f.candidates, n_runs=runs, budget=f.budget, seed=_seed(seed, "cal", f.name), coverage_first=coverage_first)
        res["families"][f.name] = {"n_runs": c.n_runs, "n_identified": c.n_identified, "n_wrong": c.n_wrong, "expected_wrong": c.expected_wrong,
                                   "z": c.z, "mean_posterior_top": c.mean_posterior_top, "error_rate_ci_wilson": list(c.error_rate_ci)}
        if c.n_identified >= 1 and math.isfinite(c.z):
            zs.append(abs(c.z))
        records.append((np.asarray(c.p_top, float), np.asarray(c.wrong, float)))
    res["max_abs_z"] = max(zs) if len(zs) == len(fams) else None       # undefined unless every family identified at least once
    res["max_abs_z_ci"] = None
    if res["max_abs_z"] is not None and n_boot >= 20:
        rng = np.random.default_rng(_seed(seed, "cal-boot"))
        reps = np.empty(n_boot)
        for b in range(n_boot):
            per_family = []
            for pt, w in records:
                idx = rng.integers(0, len(pt), len(pt))
                z = calibration_z(pt[idx], w[idx])
                per_family.append(min(abs(z), Z_CAP))
            reps[b] = max(per_family)
        lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
        res["max_abs_z_ci"] = {"estimate": float(res["max_abs_z"]), "lo": min(lo, float(res["max_abs_z"])), "hi": max(hi, float(res["max_abs_z"])),
                               "n_clusters": int(min(len(pt) for pt, _ in records)), "level": 0.95}
    res["note"] = ("truth drawn from the prior, planner = EIG; a Bayesian posterior is calibrated at data-dependent stopping times, so an exact "
                   "implementation gives |z| ~ N(0,1)-sized values and a wrong likelihood / prior / do-semantics does not. Checks the implementation, not the world. "
                   "The interval resamples identified runs within each family (percentile bootstrap), so it also reflects how few runs the statistic rests on; "
                   "its upper bound is what a gate compares to a threshold.")
    return res


def _run_outside(case: OutsideCase, run: int, protocol: str, seed: int, coverage_first: bool = False) -> Dict[str, Any]:
    f = case.family
    ex = SimulatorExecutor(CausalSandbox(case.truth), seed=_seed(seed, "oos", case.name, run), executor_id=f"sandbox:{case.truth.hid}:{run}")
    eng = CEEEngine(f.space, ex, None, log=CausalLog(log_id=f"oos:{case.name}:{protocol}:{run}"), budget=f.budget if protocol == "budget" else Budget(), seed=seed,
                    coverage_first=coverage_first and protocol == "budget")
    if protocol == "budget":
        c = eng.run(f.candidates)
    else:
        for e in f.high_data:
            eng.execute(e)
        c = eng.conclude()
    naive = float("nan") if eng.posterior is None else float(eng.posterior.max())
    return {"kind": c.kind, "naive_top_posterior": naive, "gof_p": c.gof_p, "n_experiments": len(eng.outcomes)}


def out_of_space(cases: Sequence[OutsideCase], runs: int, seed: int, coverage_first: bool = False) -> Dict[str, Any]:
    res: Dict[str, Any] = {"cases": {}}
    pooled = {"budget": [0, 0, 0, 0], "high_data": [0, 0, 0, 0]}          # flagged, identified, naive-confident, n
    for case in cases:
        entry: Dict[str, Any] = {}
        for protocol in ("budget", "high_data"):
            rs = [_run_outside(case, r, protocol, seed, coverage_first) for r in range(runs)]
            fl = sum(r["kind"] == "out_of_space" for r in rs)
            idn = sum(r["kind"] == "identified" for r in rs)
            nc = sum((r["naive_top_posterior"] >= 0.95) for r in rs if r["naive_top_posterior"] == r["naive_top_posterior"])
            kinds: Dict[str, int] = {}
            for r in rs:
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            entry[protocol] = {"n": len(rs), "flagged_out_of_space": _ci(fl, len(rs)), "falsely_identified": _ci(idn, len(rs)),
                               "naive_posterior_confident_ge_0.95": _ci(nc, len(rs)), "conclusion_kinds": kinds}
            for a, v in zip(range(4), (fl, idn, nc, len(rs))):
                pooled[protocol][a] += v
        res["cases"][case.name] = entry
    for protocol, (fl, idn, nc, n) in pooled.items():
        res[f"pooled_{protocol}"] = {"flagged_out_of_space": _ci(fl, n), "falsely_identified": _ci(idn, n), "naive_posterior_confident_ge_0.95": _ci(nc, n)}
    res["protocols"] = {"budget": "the in-space experiment candidates and budget (the same data an in-space run would have)",
                        "high_data": "a fixed data-rich protocol (200 samples per experiment; shows what the guard can do when the data are not the limit)"}
    res["hazard"] = ("'naive_posterior_confident' counts runs in which the posterior, ignoring the guard, would put >= 0.95 on a hypothesis although the truth "
                     "is outside the space: the failure the guard exists to prevent. If it is ~0 the case would prove nothing.")
    return res


# ------------------------------------------------------------------------------------------------------------------ executable invariants
def _obs_outcome(truth: SCM, rng: np.random.Generator, index: int, n: int = 200) -> Outcome:
    return Outcome("obs", (), n, tuple(int(c) for c in truth.sample_counts(None, n, rng)), Provenance.SIMULATED, "probe", 0, index)


def inv_observation_cannot_separate(fams: Sequence[Family], ident: Dict[str, Any], seed: int) -> Tuple[bool, Dict[str, Any]]:
    det: Dict[str, Any] = {"families": {}}
    ok = True
    for f in fams:
        hs = list(f.space)
        uniform = np.ones(len(hs)) / len(hs)
        e_obs = float(expected_information_gain(hs, uniform, observe(50)).eig)
        rep = identifiability_report(hs, list(f.candidates))
        equivalent = all(p["observationally_equivalent"] for p in rep["pairs"])
        separable = rep["unseparable_pairs"] == []
        worst_move, kinds = 0.0, []
        for ti, truth in enumerate(hs):
            eng = CEEEngine(hs, None)
            rng = np.random.default_rng(_seed(seed, "obs-only", f.name, ti))
            for i in range(30):
                eng.ingest(_obs_outcome(truth, rng, i))
            worst_move = max(worst_move, float(np.abs(eng.posterior - uniform).max()))
            kinds.append(eng.conclude(record=False).kind)
        obs_strategy = ident["families"][f.name]["summary"]["observational"]
        no_obs_id = obs_strategy["identified_rate"] == 0.0 and abs(obs_strategy["mean_log_loss"] - math.log(len(hs))) < 1e-9
        fam_ok = bool(e_obs < 1e-12 and equivalent and separable and worst_move < 1e-12 and set(kinds) == {"unresolved"} and no_obs_id)
        det["families"][f.name] = {"observational_eig_nats": e_obs, "all_pairs_observationally_equivalent": equivalent, "every_pair_separable_by_the_candidates": separable,
                                   "max_posterior_move_after_6000_observational_samples": worst_move, "conclusions_from_observation_only": kinds,
                                   "observational_strategy_never_identifies": no_obs_id, "ok": fam_ok}
        ok &= fam_ok
    # counter-case: the SAME checker must see separation when it exists (a collider IS observationally distinguishable from the chain class)
    ctrl = three_variable_family(with_collider=True)
    crep = identifiability_report(ctrl, [observe()])
    ctrl_sees = any((not p["observationally_equivalent"]) and p["separable_by_candidates"] for p in crep["pairs"])
    det["control_family_with_collider_is_separable_by_observation"] = bool(ctrl_sees)
    return bool(ok and ctrl_sees), det


def inv_outcomes_only_from_executors(fams: Sequence[Family], logs: Sequence[CausalLog], classes: ClassSpace) -> Tuple[bool, Dict[str, Any]]:
    hs = list(fams[0].space)
    eng = CEEEngine(hs, None)
    refused = {}
    for prov in (Provenance.PREDICTED, Provenance.INFERRED):
        o = Outcome("do(X=1)", (("X", 1),), 10, (0, 0, 3, 7), prov, "probe", 0, 0)
        for where, call in (("engine.ingest", lambda o=o: eng.ingest(o)), ("log.append_outcome", lambda o=o: CausalLog().append_outcome(o, 1.0))):
            try:
                call()
                refused[f"{prov.value}:{where}"] = False
            except ProvenanceError:
                refused[f"{prov.value}:{where}"] = True
    rec = RecordFactory(classes, "probe-model", "probe-encoder").make(np.zeros(classes.n), "probe", 0, "probe-0")
    try:
        CausalLog().append_evidence(rec)
        evidence_refused = False
    except ProvenanceError:
        evidence_refused = True
    outcome_events = [o for lg in logs for o in lg.outcome_records()]
    all_simulated = bool(outcome_events) and all(o["provenance"] == Provenance.SIMULATED.value and o["executor_id"] for o in outcome_events)
    ok = all(refused.values()) and len(eng.outcomes) == 0 and evidence_refused and all_simulated
    return ok, {"predicted_or_inferred_outcomes_refused": refused, "engine_state_unchanged": len(eng.outcomes) == 0, "evidence_record_refused_by_the_causal_log": evidence_refused,
                "outcome_events_inspected": len(outcome_events), "all_simulated_with_executor_id": all_simulated}


def inv_real_system_needs_approval(f: Family) -> Tuple[bool, Dict[str, Any]]:
    hs, truth = list(f.space), f.space[0]
    det: Dict[str, Any] = {"test_double": "_FakeRealExecutor (provenance OBSERVED; no physical system exists in this package)"}
    # 1) the default log refuses OBSERVED outcomes outright
    try:
        CEEEngine(hs, _FakeRealExecutor(truth)).execute(do("X", 1, 10))
        det["default_log_refuses_observed"] = False
    except ProvenanceError:
        det["default_log_refuses_observed"] = True
    # 2) a permissive log but no / a denying approver: nothing runs, and the refusal is logged
    refusals = []
    for name, approver in (("no_approver", None), ("denying_approver", lambda e, ctx: Approval(False, "alice", "not now"))):
        eng = CEEEngine(hs, _FakeRealExecutor(truth), log=CausalLog(admit_observed=True))
        try:
            eng.execute(do("X", 1, 10), approver)
            refusals.append((name, False))
        except ApprovalRequired:
            logged = eng.log.events("cee_approval")
            refusals.append((name, bool(not eng.outcomes and logged and logged[-1]["approved"] is False)))
    det["refusals_logged_and_nothing_ran"] = dict(refusals)
    # 3) approved: runs, the approver is logged, outcomes are OBSERVED, the claim is flagged real-world and stays UNVALIDATED
    eng = CEEEngine(hs, _FakeRealExecutor(truth), log=CausalLog(admit_observed=True))
    for e in [do("X", 1, 40), do("Y", 1, 40), do("X", 1, 40), do("Y", 1, 40)]:
        eng.execute(e, lambda e_, ctx_: Approval(True, "bob", "reviewed protocol"))
    ap = eng.log.events("cee_approval")
    c = eng.conclude(record=False)
    claim_ok = bool(c.kind == "identified" and c.claims and c.claims[0].about_real_world and c.claims[0].reliability == ReliabilityStatus.UNVALIDATED)
    det["approved_runs_are_logged_with_the_approver"] = bool(len(ap) == 4 and all(a["approved"] and a["approver_id"] == "bob" for a in ap))
    det["approved_claim_is_real_world_but_unvalidated"] = claim_ok
    # 4) the shipped real-world executor implements nothing: even when approved it intervenes on nothing and records nothing
    stub = CEEEngine(hs, RealWorldExecutor(), log=CausalLog(admit_observed=True))
    try:
        stub.execute(do("X", 1, 10), lambda e_, ctx_: Approval(True, "carol"))
        det["shipped_stub_intervenes_on_nothing"] = False
    except NotImplementedError:
        det["shipped_stub_intervenes_on_nothing"] = bool(not stub.outcomes and stub.spent == 0.0)
    ok = bool(det["default_log_refuses_observed"] and all(v for _, v in refusals) and det["approved_runs_are_logged_with_the_approver"] and claim_ok
              and det["shipped_stub_intervenes_on_nothing"])
    return ok, det


def _rechain(log: CausalLog) -> None:
    prev = log.genesis
    for e in log.entries:
        e["prev"] = prev
        e["hash"] = _entry_hash(prev, e["kind"], e["i"], e["body"])
        prev = e["hash"]


def inv_audit_log_replays(f: Family, work: Path, seed: int) -> Tuple[bool, Dict[str, Any], CausalLog]:
    hs, truth = list(f.space), f.space[2]
    work.mkdir(parents=True, exist_ok=True)

    def engine(log: CausalLog, hyps=hs, prior=None) -> CEEEngine:
        return CEEEngine(hyps, SimulatorExecutor(CausalSandbox(truth), seed=_seed(seed, "replay"), executor_id="sandbox"), prior, log=log, budget=f.budget)

    full = engine(CausalLog(log_id="replay-full"))
    full.run(f.candidates)
    path = work / "replay.jsonl"
    path.unlink(missing_ok=True)
    part = engine(CausalLog(path=path))
    part.run(f.candidates, max_steps=1)
    n_before = len(part.outcomes)
    del part                                                                      # "crash": only the file survives
    resumed = engine(CausalLog(path=path))
    restored = len(resumed.outcomes)
    resumed.run(f.candidates)
    same = bool([o.digest() for o in resumed.outcomes] == [o.digest() for o in full.outcomes] and np.array_equal(resumed.posterior, full.posterior))
    c_full, c_res = full.conclude(record=False), resumed.conclude(record=False)
    same_conclusion = bool((c_full.kind, c_full.top, c_full.gof_p, c_full.posterior) == (c_res.kind, c_res.top, c_res.gof_p, c_res.posterior))
    file_ok = bool(CausalLog(path=path).verify().ok)
    det: Dict[str, Any] = {"outcomes_before_crash": n_before, "outcomes_restored_from_file": restored, "resumed_run_identical_to_uninterrupted": same,
                           "conclusion_identical": same_conclusion, "persisted_log_verifies": file_ok}
    # tampering: the chain notices an in-place edit; a re-chained edit is caught by the external anchor and by replay
    tamper: Dict[str, bool] = {}
    for edit in ("counts", "posterior"):
        eng = engine(CausalLog(log_id=f"tamper-{edit}"))
        eng.run(f.candidates)
        anchor = eng.log.anchor()
        i = next(k for k, e in enumerate(eng.log.entries) if e["body"].get("event") == ("cee_outcome" if edit == "counts" else "cee_update"))
        body = eng.log.entries[i]["body"]
        if edit == "counts":
            c = list(body["counts"])
            a, b = int(np.argmax(c)), int(np.argmin(c))
            c[a] -= 1
            c[b] += 1
            body["counts"] = c
        else:
            body["posterior"] = [0.9] + [0.1 / (len(hs) - 1)] * (len(hs) - 1)
        chain_notices = not eng.log.verify().ok
        _rechain(eng.log)
        rechained_ok = eng.log.verify().ok
        anchor_notices = not eng.log.verify(anchor=anchor).ok
        try:
            CEEEngine(hs, None, log=eng.log)
            replay_refuses = False
        except IntegrityError:
            replay_refuses = True
        tamper[edit] = bool(chain_notices and rechained_ok and anchor_notices and replay_refuses)
    det["tampering_detected"] = tamper
    # resume must refuse a different prior or space
    mismatch = []
    for name, kw in (("different_prior", {"prior": [0.5, 0.3, 0.2][:len(hs)] if len(hs) == 3 else None}),):
        try:
            engine(CausalLog(path=path), **{k: v for k, v in kw.items() if v is not None}) if kw.get("prior") is not None else None
            mismatch.append((name, kw.get("prior") is None))
        except IntegrityError:
            mismatch.append((name, True))
    det["resume_refuses_a_different_prior"] = dict(mismatch)
    ok = bool(same and same_conclusion and file_ok and restored == n_before and all(tamper.values()) and all(v for _, v in mismatch))
    return ok, det, CausalLog(path=path)


def inv_claims_scoped(f: Family, demo_dir: Path, seed: int) -> Tuple[bool, Dict[str, Any], List[CausalLog]]:
    """Run identification once per truth, writing the LAST run as the shipped demo artefacts (file-backed log + claim); check every claim."""
    hs = list(f.space)
    demo_dir.mkdir(parents=True, exist_ok=True)
    logs: List[CausalLog] = []
    rows: List[Dict[str, Any]] = []
    ok = True
    demo_claim: Optional[Dict[str, Any]] = None
    for ti, truth in enumerate(hs):
        last = ti == len(hs) - 1
        path = demo_dir / "cee_log.jsonl"
        if last:
            path.unlink(missing_ok=True)
        log = CausalLog(path=path, log_id="cee-demo") if last else CausalLog(log_id=f"claims-{ti}")
        eng = CEEEngine(hs, SimulatorExecutor(CausalSandbox(truth), seed=_seed(seed, "claims", ti), executor_id=f"sandbox:{truth.hid}"), None, log=log, budget=f.budget)
        c = eng.run(f.candidates)
        logs.append(log)
        if c.kind != "identified":
            rows.append({"truth": truth.hid, "kind": c.kind, "claims": 0, "ok": False})
            ok = False
            continue
        (claim,) = c.claims
        tampered = dataclasses.replace(claim, n_outcomes=claim.n_outcomes - 1)
        checks = {"scope_says_closed": "CLOSED" in claim.scope and "not a general causal-discovery claim" in claim.scope,
                  "inferred_and_unvalidated": claim.provenance == Provenance.INFERRED and claim.reliability == ReliabilityStatus.UNVALIDATED,
                  "executors_all_simulated": claim.executor_provenance == (Provenance.SIMULATED.value,) and not claim.about_real_world,
                  "correct_hypothesis": claim.hypothesis == truth.hid, "re_derivable_from_log": bool(verify_claim(claim, log, hs)),
                  "tampered_claim_rejected": not verify_claim(tampered, log, hs), "conclusion_rule_status_travels": c.rule.status == "UNVALIDATED_DEFAULTS"}
        rows.append({"truth": truth.hid, "kind": c.kind, "claims": len(c.claims), "checks": checks, "ok": all(checks.values())})
        ok &= all(checks.values())
        if last:
            demo_claim = claim.to_dict()
    # an out-of-space conclusion carries no claim at all
    case = outside_cases()[0]
    oos = CEEEngine(case.family.space, SimulatorExecutor(CausalSandbox(case.truth), seed=_seed(seed, "claims-oos"), executor_id="sandbox:oos"), None,
                    log=CausalLog(log_id="claims-oos"), budget=Budget())
    for e in case.family.high_data:
        oos.execute(e)
    c_oos = oos.conclude(record=False)
    no_claim_outside = bool(c_oos.kind == "out_of_space" and not c_oos.claims)
    ok &= no_claim_outside
    if demo_claim is not None:
        (demo_dir / "cee_claim.json").write_text(__import__("json").dumps(demo_claim, indent=2, sort_keys=True), encoding="utf-8")
        (demo_dir / "cee_hypotheses.json").write_text(__import__("json").dumps(
            [{"hid": s.hid, "description": s.description, "digest": s.digest()} for s in hs], indent=2, sort_keys=True), encoding="utf-8")
    return bool(ok), {"per_truth": rows, "out_of_space_conclusion_carries_no_claim": no_claim_outside, "out_of_space_kind": c_oos.kind}, logs


# ------------------------------------------------------------------------------------------------------------------ the study
@dataclass
class CausalStudy:
    metrics: Dict[str, Any]
    gates: Dict[str, Any]
    invariants: Dict[str, bool]
    details: Dict[str, Any]
    claims: List[str]
    notes: List[str]


def run_causal_study(work: Path, demo_dir: Path, seed: int, runs: int, calibration_runs: int, n_boot: int, classes: ClassSpace,
                     coverage_first: bool = False, samples_per_experiment: Optional[int] = None, outside: str = "design") -> CausalStudy:
    if runs < 2 or calibration_runs < 2:
        raise ConfigError("the causal study needs at least 2 runs per truth and 2 calibration runs")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    fams = families()
    cases = outside_cases()
    if outside == "all":
        cases = (*cases, *outside_cases_heldout())
    if samples_per_experiment is not None:
        fams = tuple(with_samples(f, samples_per_experiment) for f in fams)
        cases = tuple(dataclasses.replace(c, family=with_samples(c.family, samples_per_experiment)) for c in cases)
    ident = identification(fams, runs, n_boot, seed, coverage_first)
    cal = calibration(fams, calibration_runs, seed, n_boot, coverage_first)
    oos = out_of_space(cases, runs, seed, coverage_first)
    inv: Dict[str, bool] = {}
    det: Dict[str, Any] = {}
    inv["observation_cannot_separate_equivalent_hypotheses"], det["observation_cannot_separate_equivalent_hypotheses"] = inv_observation_cannot_separate(fams, ident, seed)
    ok_replay, det["audit_log_replays"], replay_log = inv_audit_log_replays(fams[1], work, seed)
    inv["audit_log_replays"] = ok_replay
    ok_claims, det["claims_scoped_to_closed_space"], claim_logs = inv_claims_scoped(fams[1], demo_dir, seed)
    inv["claims_scoped_to_closed_space"] = ok_claims
    inv["outcomes_only_from_executors"], det["outcomes_only_from_executors"] = inv_outcomes_only_from_executors(fams, [replay_log, *claim_logs], classes)
    inv["real_system_needs_approval"], det["real_system_needs_approval"] = inv_real_system_needs_approval(fams[0])
    gates: Dict[str, Any] = {"identification_rate": ident["pooled_identification_rate"], "out_of_space_detection_rate": oos["pooled_budget"]["flagged_out_of_space"]}
    if cal["max_abs_z_ci"] is not None:
        gates["calibration_abs_z"] = cal["max_abs_z_ci"]
    p = ident["pooled_identification_rate"]
    o = oos["pooled_budget"]["flagged_out_of_space"]
    oh = oos["pooled_high_data"]["flagged_out_of_space"]
    fi = oos["pooled_budget"]["falsely_identified"]
    notes = ["W7 is evaluated on SIMULATED closed hypothesis spaces only (B-011): no real-system executor exists in this package and none was run",
             f"{runs} runs per truth (identification, out-of-space) and {calibration_runs} calibration runs per family: these are smoke-sized counts unless the run config says otherwise",
             "the conclusion rule (tau, bf_min, alpha_gof) is a documented default marked UNVALIDATED_DEFAULTS, not a derived or frozen criterion"]
    claims = [f"SIMULATED, closed space: correct identification {p['estimate']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}] over {p['n_clusters']} runs (two- and three-variable families, planner = exact EIG)",
              f"SIMULATED: a truth outside the space was flagged out_of_space in {o['estimate']:.3f} [{o['lo']:.3f}, {o['hi']:.3f}] of {o['n_clusters']} runs under the in-space budget "
              f"({oh['estimate']:.3f} [{oh['lo']:.3f}, {oh['hi']:.3f}] with a data-rich protocol) and falsely identified in {fi['estimate']:.3f} [{fi['lo']:.3f}, {fi['hi']:.3f}]",
              "every causal claim carries the scope 'CLOSED hypothesis space ... not a general causal-discovery claim', provenance INFERRED and reliability UNVALIDATED"]
    if cal["max_abs_z"] is not None:
        zc = cal["max_abs_z_ci"]
        spread = f" [{zc['lo']:.2f}, {zc['hi']:.2f}] (bootstrap over identified runs)" if zc else " (no interval: too few bootstrap replicates requested)"
        claims.append(f"SIMULATED calibration check: max |z| over families = {cal['max_abs_z']:.2f}{spread} (a measurement of the implementation, not a gate result)")
    metrics = {"identification": ident, "calibration": cal, "out_of_space": oos}
    return CausalStudy(metrics, gates, inv, det, claims, notes)
