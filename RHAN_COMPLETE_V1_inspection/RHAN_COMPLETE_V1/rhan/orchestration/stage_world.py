"""S5 / S6: the W4 predictive latent world model - gate G6.

S5  W4-Passive on OBSERVED sequences.  Given the last <= H observations of an object (frozen-feature space) and a QUERY camera pose at a later
    frame, predict the representation there: a heteroscedastic Gaussian over the residual to the last observation, a visibility probability and a
    latent summary.  It models how a *captured* object's representation changes with viewpoint; it says NOTHING about what an agent's action
    would cause.  No pixels are generated (the targets are frozen features), so there is no representation-collapse failure mode to regularise.

S6  W4-Action on a SIMULATOR (``ControlledViewWorld``).  The query is an action instead of a pose.  No real action-labelled data exists in this
    project (BLOCKERS B-006), so every S6 number concerns the simulator (provenance SIMULATED) and transfers nowhere.  Before training, the
    logged actions are audited for identifiability, and a deliberately confounded policy is audited as a NEGATIVE CONTROL: an audit that accepts
    that data would be useless, and the invariant ``action_identifiability_audit_passed`` requires both outcomes.

Protocol (S5).  TRAIN windows fit; DEV is split by sequence into DEV-A (validation / early stopping / choice of the best baseline) and DEV-B (every
reported number); CALIB windows fit the residual scale of the predictive intervals; TEST is not touched.  Windows are built identically for every
model.  The primary comparison metric is the Gaussian NLL (the model is probabilistic); MSE is reported beside it.  "Skill" = baseline - model
(positive = the model is better), cluster = sequence.  Nothing here claims a gate passes: it measures.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from ..core.errors import ProvenanceError, StageBlocked
from ..core.hashing import sha256_bytes
from ..core.provenance import Provenance, SplitRole
from ..core.seed import derive_seed
from ..belief.engine import BeliefEngine
from ..evaluation.stats import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from ..evidence import DependenceModel, IntegratorConfig, integrate_set
from ..ledger.ledger import EvidenceLedger
from ..objects.encoder import camera_pose_features
from ..simulator.object_world import ControlledViewWorld, collect_action_dataset
from ..world_model import (ModelSet, Persistence, PredictedObservation, PredictorConfig, ResidualScale, RidgeAction, RidgePose, TemporalAverage,
                           assert_no_future_leakage, audit_action_dataset, hypothetical_record, make_windows, train_world_model, uncertainty_validity)
from ..world_model.data import Windows
from ..world_model.state import ObjectTrajectory
from ..world_model.training import evaluate_world_model, gaussian_nll
from .common import ci_dict, cluster_bootstrap_stat, load_data, role_indices, split_halves
from .configs import ActionWorldConfig, WorldConfig, train_config
from .context import StageContext, StageOutcome, StageStatus
from .stage_perception import _SMOKE_TRAIN
from .stage_reliability import seq_set_id

_WORLD_TRAIN = {**_SMOKE_TRAIN, "max_steps": 400, "lr": 2e-3, "eval_every_steps": 100, "checkpoint_every_steps": 100}
LEARNED_BASELINES = ("gru",)
CLASSICAL_BASELINES = ("temporal_average", "ridge_pose")


# ------------------------------------------------------------------------------------------------------------------ shared helpers
def world_inputs(ctx: StageContext, vd, feature_from: str) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row features and visibility the S5 world model was trained on (S7/S9 must use exactly the same)."""
    if feature_from == "S2":
        return ctx.load_npy("S2", "object_features.npy").astype(np.float32), ctx.load_npy("S2", "visibility.npy").astype(np.float32)
    vis = np.ones(len(vd), np.float32) if vd.visibility is None else np.asarray(vd.visibility, np.float32)
    return vd.cls.astype(np.float32), vis


def pose_array(vd) -> Tuple[np.ndarray, int]:
    """(N, 7) absolute camera-pose descriptors; rows without a camera get zeros and are counted."""
    out = np.zeros((len(vd), 7), np.float32)
    missing = 0
    for i, c in enumerate(vd.cameras):
        if c is None:
            missing += 1
        else:
            out[i] = camera_pose_features(c)
    return out, missing


def _skill(ref: np.ndarray, model: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> Dict[str, float]:
    """mean(ref - model): positive = the model has the lower loss."""
    return ci_dict(paired_cluster_bootstrap_diff(ref, model, clusters, n_boot=n_boot, seed=seed))


def interval_coverage(mean: np.ndarray, std: np.ndarray, target: np.ndarray, level: float) -> np.ndarray:
    """Per-window share of feature dims whose target lies inside the central ``level`` interval."""
    half = norm.ppf(0.5 + level / 2.0)
    return (np.abs(target - mean) <= half * np.maximum(std, 1e-9)).mean(1)


def padding_invariant(predict, w: Windows, n: int = 256) -> Tuple[bool, int]:
    """Predictions must not depend on what sits in padded history slots (a missing frame is a missing frame, not a zero vector)."""
    sub = w.subset(np.arange(min(n, len(w))))
    pad = ~sub.hmask
    n_pad = int(pad.any(1).sum())
    if n_pad == 0:
        return True, 0
    junk = dataclasses.replace(sub, hx=sub.hx.copy(), hpose=sub.hpose.copy(), hvis=sub.hvis.copy(), hdt=sub.hdt.copy())
    junk.hx[pad], junk.hpose[pad], junk.hvis[pad], junk.hdt[pad] = 123.0, -9.0, 7.0, 55.0
    a, b = predict(sub), predict(junk)
    return bool(np.allclose(a["mean"], b["mean"], atol=1e-4) and np.allclose(a["std"], b["std"], atol=1e-4)), n_pad


def leakage_report(named: Dict[str, Windows], allowed_seqs: Dict[str, Sequence[str]]) -> Dict[str, Any]:
    """Every window set: history strictly before the query, and only sequences of its own role."""
    out: Dict[str, Any] = {"ok": True, "sets": {}}
    sets = {k: set(map(str, v)) for k, v in allowed_seqs.items()}
    for name, w in named.items():
        try:
            assert_no_future_leakage(w)
            fut = True
        except AssertionError:
            fut = False
        own = set(map(str, np.unique(w.seq)))
        in_role = own <= sets[name]
        out["sets"][name] = {"n_windows": len(w), "n_sequences": len(own), "history_strictly_before_query": fut, "only_own_role_sequences": in_role}
        out["ok"] &= fut and in_role
    names = list(named)
    disjoint = True
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a.startswith("eval") and b.startswith("eval"):
                continue                      # eval and eval_drop are the same sequences by construction
            disjoint &= not (set(map(str, np.unique(named[a].seq))) & set(map(str, np.unique(named[b].seq))))
    out["role_sequences_disjoint"] = bool(disjoint)
    out["ok"] &= disjoint
    return out


def provenance_checks(ms: ModelSet, w: Windows, classes, model_id: str) -> Dict[str, Any]:
    """Behavioural checks on THIS run's own forecasts: predictions are typed PREDICTED, cannot become evidence, and are refused by the ledger
    (through the belief engine, the only writer) and by the production integrator."""
    sub = w.subset(np.arange(min(8, len(w))))
    out = ms.predict(sub)
    pred = PredictedObservation(f"obj-{sub.seq[0]}", int(sub.query_frame[0]), out["mean"][0], out["std"][0], float(out["vis"][0]),
                                out["epistemic_std"][0] if ms.epistemic_available else None, model_id)
    res: Dict[str, Any] = {"typed_predicted_unvalidated": pred.provenance == Provenance.PREDICTED and pred.reliability == "UNVALIDATED"}

    def refused(fn) -> bool:
        try:
            fn()
        except ProvenanceError:
            return True
        return False

    res["as_evidence_record_refused"] = refused(pred.as_evidence_record)
    res["trajectory_refuses_predicted_type"] = refused(lambda: ObjectTrajectory("o", Provenance.PREDICTED))
    hyp = hypothetical_record(pred, pred.mean, np.zeros(classes.n), classes.space_id, "stage-check", str(sub.seq[0]), "s5-check")
    res["hypothetical_is_predicted"] = hyp.provenance == Provenance.PREDICTED
    eng = BeliefEngine(EvidenceLedger(None, ledger_id="s5-provenance-check"), classes)
    res["ledger_refuses_hypothetical"] = refused(lambda: eng.ingest(hyp))
    res["production_integrator_refuses_hypothetical"] = refused(lambda: integrate_set([hyp], DependenceModel(), IntegratorConfig(), n_classes=classes.n))
    res["ledger_stayed_empty"] = len(eng.ledger) == 0
    res["ok"] = bool(all(v for v in res.values() if isinstance(v, bool)))
    return res


def _learned_predict(model) -> Any:
    def f(w: Windows) -> Dict[str, Any]:
        m, s, v, z = model.predict_np(w)
        return {"mean": m, "std": s, "vis": v}
    return f


def _train_member(ctx: StageContext, tag: str, kind: str, feat_dim: int, d_model: int, d_latent: int, w_tr: Windows, w_val: Windows, seed_off: int,
                  overrides: Dict[str, Any], vis_weight: float, action_dim: int = 0, use_query_pose: bool = True):
    pcfg = PredictorConfig(feat_dim=feat_dim, d_model=d_model, d_latent=d_latent, kind=kind, action_dim=action_dim, use_query_pose=use_query_pose)
    tc = train_config(f"{ctx.stage_id}-{tag}", ctx.seed + seed_off, overrides, **_WORLD_TRAIN)
    model, res = train_world_model(w_tr, w_val, pcfg, tc, ctx.dir / f"ckpt_{tag}", vis_weight=vis_weight, session=ctx.session, store=ctx.store)
    return model, res


# ------------------------------------------------------------------------------------------------------------------ S5
def run_s5(ctx: StageContext) -> StageOutcome:
    cfg: WorldConfig = ctx.cfg                                          # type: ignore[assignment]
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    tr, dv, cb = ix[SplitRole.TRAIN], ix[SplitRole.DEV], ix[SplitRole.CALIB]
    notes: List[str] = []
    feats, vis = world_inputs(ctx, vd, cfg.feature_from)
    poses, n_missing = pose_array(vd)
    if n_missing == len(vd):
        raise StageBlocked("S5 needs camera poses (a viewpoint-conditioned model is meaningless without them); the data has none")
    if n_missing:
        notes.append(f"{n_missing} of {len(vd)} rows have no camera: their pose descriptor is all-zero (the model cannot condition on them)")
    a_rows, b_rows = split_halves(vd, dv, "s5-dev")
    for name, rows in (("DEV-A", a_rows), ("DEV-B", b_rows), ("CALIB", cb)):
        if len({vd.seq_ids[i] for i in rows}) < 2:
            raise StageBlocked(f"S5 needs at least 2 sequences in {name}")
    D = feats.shape[1]

    def mk(rows, **kw) -> Windows:
        return make_windows(feats, poses, vis, vd.seq_ids, vd.frame_ids, rows, history=cfg.history, max_ahead=cfg.max_ahead, seed=ctx.seed, **kw)

    W = {"train": mk(tr, drop_prob=cfg.train_drop_prob), "val": mk(a_rows), "calib": mk(cb), "eval": mk(b_rows), "eval_drop": mk(b_rows, drop_prob=cfg.eval_drop_prob)}
    seqs_of = lambda rows: sorted({vd.seq_ids[i] for i in rows})
    leak = leakage_report(W, {"train": seqs_of(tr), "val": seqs_of(a_rows), "calib": seqs_of(cb), "eval": seqs_of(b_rows), "eval_drop": seqs_of(b_rows)})

    # ---- models: learned members, GRU baseline, classical baselines (all fitted on TRAIN windows) ----
    members = []
    for i in range(cfg.n_members):
        m, res = _train_member(ctx, f"m{i}", "transformer", D, cfg.d_model, cfg.d_latent, W["train"], W["val"], 7919 * i, cfg.train, cfg.vis_weight)
        if res.status != "DONE":
            return StageOutcome(StageStatus.PAUSED, {"member": i, "step": res.step}, [f"paused: {res.stop_reason}"])
        members.append(m)
    gru = None
    if cfg.gru_baseline:
        gru, res = _train_member(ctx, "gru", "gru", D, cfg.d_model, cfg.d_latent, W["train"], W["val"], 104729, cfg.train, cfg.vis_weight)
        if res.status != "DONE":
            return StageOutcome(StageStatus.PAUSED, {"member": "gru", "step": res.step}, [f"paused: {res.stop_reason}"])
    pers, tavg, ridge = Persistence().fit(W["train"]), TemporalAverage().fit(W["train"]), RidgePose().fit(W["train"])
    ms = ModelSet(members)
    data_id = seq_set_id(vd, cb, "s5-calib")

    def predict_all(w: Windows, scaled_model: bool = True) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        o = ms.predict(w)
        d = {"persistence": pers.predict(w), "temporal_average": tavg.predict(w), "ridge_pose": ridge.predict(w)}
        if gru is not None:
            d["gru"] = gru.predict_np(w)[:2]
        d["world_model"] = (o["mean"], o["std"])
        return d

    # ---- CALIB-fitted interval scale (the only use of CALIB here) ----
    oc = ms.predict(W["calib"])
    rs = ResidualScale().fit(oc["mean"], oc["std"], W["calib"].tx, SplitRole.CALIB, data_id)
    ms.scale, ms.scale_fit_id = rs.scale, data_id
    ms.save(ctx.dir / "world")
    ctx.write_json("residual_scale.json", {"scale": rs.scale, "fit_data_id": data_id, "role": "CALIB", "status": "UNVALIDATED until coverage is checked on unseen data"})

    # ---- best baseline chosen on DEV-A, never on DEV-B ----
    pv = predict_all(W["val"])
    cands = [b for b in (*CLASSICAL_BASELINES, *LEARNED_BASELINES) if b in pv]
    val_nll = {b: float(gaussian_nll(*pv[b], W["val"].tx).mean()) for b in cands}
    best_baseline = min(cands, key=lambda b: val_nll[b])

    # ---- DEV-B evaluation ----
    ev = W["eval"]
    pe = predict_all(ev)
    oe = ms.predict(ev)
    pe["world_model_interval_scaled"] = (oe["mean"], oe["std"] * rs.scale)
    table = evaluate_world_model(pe, ev, reference="persistence", n_boot=cfg.n_boot, seed=ctx.seed)
    nll = {k: gaussian_nll(m, s, ev.tx) for k, (m, s) in pe.items()}
    mse = {k: ((m - ev.tx) ** 2).mean(1) for k, (m, s) in pe.items()}
    skill_pers = _skill(nll["persistence"], nll["world_model"], ev.seq, cfg.n_boot, ctx.seed)
    skill_best = _skill(nll[best_baseline], nll["world_model"], ev.seq, cfg.n_boot, ctx.seed)
    skill_pers_mse = _skill(mse["persistence"], mse["world_model"], ev.seq, cfg.n_boot, ctx.seed)
    skill_best_mse = _skill(mse[best_baseline], mse["world_model"], ev.seq, cfg.n_boot, ctx.seed)
    cov_w = interval_coverage(oe["mean"], oe["std"] * rs.scale, ev.tx, cfg.nominal_level)
    cov_err = cluster_bootstrap_stat(lambda c: abs(float(c.mean()) - cfg.nominal_level), [cov_w], ev.seq, cfg.n_boot, ctx.seed)
    cov_raw = interval_coverage(oe["mean"], oe["std"], ev.tx, cfg.nominal_level)
    validity = {"scaled": uncertainty_validity(oe["mean"], oe["std"] * rs.scale, ev.tx, cfg.nominal_level),
                "unscaled": uncertainty_validity(oe["mean"], oe["std"], ev.tx, cfg.nominal_level)}

    # ---- missing frames (DEV-B windows with dropped history) ----
    ed = W["eval_drop"]
    od = ms.predict(ed)
    pd_ = {"persistence": pers.predict(ed), "world_model": (od["mean"], od["std"])}
    nll_d = {k: gaussian_nll(m, s, ed.tx) for k, (m, s) in pd_.items()}
    missing = {"drop_prob": cfg.eval_drop_prob, "n_windows": len(ed), "mean_valid_history": float(ed.hmask.sum(1).mean()),
               "skill_vs_persistence_nll": _skill(nll_d["persistence"], nll_d["world_model"], ed.seq, cfg.n_boot, ctx.seed),
               "all_predictions_finite": bool(np.isfinite(od["mean"]).all() and np.isfinite(od["std"]).all() and (od["std"] > 0).all())}
    pad_ok, n_pad = padding_invariant(lambda w: ms.predict(w), ed)
    missing.update({"padding_invariant": pad_ok, "n_windows_with_padding_tested": n_pad})

    # ---- by horizon (frames ahead) ----
    ahead = np.array([int(q - (h[h >= 0].max())) for q, h in zip(ev.query_frame, ev.hist_frames)])
    by_h = {}
    for h in sorted(set(ahead.tolist())):
        m_ = ahead == h
        if m_.sum() >= 2:
            by_h[f"ahead={h}"] = {"n_windows": int(m_.sum()), "skill_vs_persistence_nll": _skill(nll["persistence"][m_], nll["world_model"][m_], ev.seq[m_], cfg.n_boot, ctx.seed),
                                  "nll_world_model": float(nll["world_model"][m_].mean()), "nll_persistence": float(nll["persistence"][m_].mean())}
    prov = provenance_checks(ms, ev, vd.classes, f"s5-{ctx.layout.digest_of('S0')[:12]}")

    ctx.write_json("world_passive_dev.json", {
        "table_dev_b": table, "best_baseline_chosen_on_dev_a": best_baseline, "dev_a_nll": val_nll,
        "skill_definition": "mean over DEV-B windows of (baseline loss - world-model loss); positive = world model better; cluster = sequence",
        "skill_vs_persistence": {"nll": skill_pers, "mse": skill_pers_mse}, "skill_vs_best_baseline": {"nll": skill_best, "mse": skill_best_mse, "baseline": best_baseline},
        "interval": {"nominal": cfg.nominal_level, "scale_fitted_on_calib": rs.scale, "coverage_scaled": ci_dict(cluster_bootstrap_ci(cov_w, ev.seq, n_boot=cfg.n_boot, seed=ctx.seed)),
                     "coverage_unscaled": float(cov_raw.mean()), "abs_error_scaled": ci_dict(cov_err), "validity": validity},
        "by_horizon": by_h, "missing_frames": missing, "windows": leak, "provenance": prov,
        "uncertainty": {"epistemic_available": ms.epistemic_available, "n_members": len(members),
                        "note": "with one member only the predicted (aleatoric) spread exists; no epistemic number is reported" if not ms.epistemic_available else "epistemic = disagreement between member means"},
        "inputs": {"feature_from": cfg.feature_from, "feat_dim": D, "history": cfg.history, "max_ahead": cfg.max_ahead,
                   "windows": {k: len(v) for k, v in W.items()}, "poses_missing_rows": n_missing}})
    invariants = {"no_future_leakage": bool(leak["ok"]), "provenance_separated": bool(prov["typed_predicted_unvalidated"] and prov["as_evidence_record_refused"]
                                                                                    and prov["trajectory_refuses_predicted_type"] and prov["hypothetical_is_predicted"]),
                  "predicted_never_enters_evidence_ledger": bool(prov["ledger_refuses_hypothetical"] and prov["production_integrator_refuses_hypothetical"] and prov["ledger_stayed_empty"]),
                  "missing_frames_handled": bool(missing["all_predictions_finite"] and pad_ok and n_pad > 0)}
    gates = {"G6": {"skill_vs_persistence": skill_pers, "skill_vs_best_baseline": skill_best, "interval_coverage_abs_error": ci_dict(cov_err)}}
    claims = [f"scope={ctx.scope}: world-model NLL skill vs persistence {skill_pers['estimate']:+.4f} [{skill_pers['lo']:+.4f}, {skill_pers['hi']:+.4f}] and vs {best_baseline} "
              f"{skill_best['estimate']:+.4f} [{skill_best['lo']:+.4f}, {skill_best['hi']:+.4f}] on {skill_pers['n_clusters']} DEV-B sequences (positive = model better); a measurement, not a gate decision",
              f"interval coverage after the CALIB scale ({rs.scale:.3f}): {float(cov_w.mean()):.3f} vs nominal {cfg.nominal_level} (UNVALIDATED; DEV-B only)",
              "predictions are PREDICTED quantities: they never enter an evidence ledger or the production integrator; viewpoint change in captured sequences is not physical dynamics"]
    if not ms.epistemic_available:
        notes.append("single-member world model: no epistemic uncertainty is available or reported (set n_members >= 2)")
    metrics = {"skill_vs_persistence_nll": skill_pers, "skill_vs_best_baseline_nll": skill_best, "best_baseline": best_baseline, "interval_coverage": float(cov_w.mean()),
               "interval_abs_error": ci_dict(cov_err), "residual_scale": rs.scale, "missing_frames": missing, "windows": {k: len(v) for k, v in W.items()},
               "by_horizon": by_h, "gates": gates}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)


# ------------------------------------------------------------------------------------------------------------------ S6
def sim_world(cfg) -> ControlledViewWorld:
    """The simulator exactly as S6 configured it (S7 rebuilds it from S6's stage config)."""
    return ControlledViewWorld(n_classes=cfg.n_classes, dim=cfg.feat_dim, noise_sigma=cfg.noise_sigma, world_seed=cfg.world_seed,
                               vis_floor=cfg.vis_floor, vis_gain=cfg.vis_gain)


def run_s6(ctx: StageContext) -> StageOutcome:
    cfg: ActionWorldConfig = ctx.cfg                                    # type: ignore[assignment]

    def world() -> ControlledViewWorld:
        return sim_world(cfg)

    spec = world().action_spec
    dat = collect_action_dataset(world(), cfg.n_episodes, cfg.length, "random", seed=ctx.seed)
    conf = collect_action_dataset(world(), cfg.n_confounded_episodes, cfg.length, "confounded", seed=ctx.seed + 1)
    nz, nzc = dat["actions"].any(1), conf["actions"].any(1)
    audit = audit_action_dataset(dat["actions"][nz], dat["prev_state"][nz], spec)
    audit_neg = audit_action_dataset(conf["actions"][nzc], conf["prev_state"][nzc], spec)
    audit_info = {"random_policy": {"identifiable": audit.identifiable, "reasons": audit.reasons, "linear_cv_r2": audit.linear_r2, "nonlinear_cv_r2": audit.nonlinear_cv_r2,
                                    "coverage": audit.coverage, "n_transitions": audit.n_transitions},
                  "confounded_policy_negative_control": {"identifiable": audit_neg.identifiable, "reasons": audit_neg.reasons, "linear_cv_r2": audit_neg.linear_r2,
                                                         "nonlinear_cv_r2": audit_neg.nonlinear_cv_r2, "coverage": audit_neg.coverage},
                  "caveat": "a pass means none of the necessary conditions failed; unobserved confounders cannot be seen from logged data"}
    ctx.write_json("action_audit.json", audit_info)
    if not audit.identifiable:
        raise StageBlocked("the logged action data failed the identifiability audit: " + "; ".join(audit.reasons))

    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    n = cfg.n_episodes
    cuts = [int(round(f * n)) for f in (0.625, 0.75, 0.875)]
    rows = lambda lo, hi: np.where((eps >= lo) & (eps < hi))[0]
    split_rows = {"train": rows(0, cuts[0]), "val": rows(cuts[0], cuts[1]), "calib": rows(cuts[1], cuts[2]), "dev": rows(cuts[2], n)}
    if min(len(set(eps[r])) for r in split_rows.values()) < 2:
        raise StageBlocked("S6 needs at least 2 simulated episodes in every partition (raise n_episodes)")
    mk = lambda r: make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], r, history=cfg.history,
                                max_ahead=cfg.max_ahead, seed=ctx.seed, actions=dat["actions"])
    W = {k: mk(r) for k, r in split_rows.items()}
    leak = leakage_report(W, {k: sorted({str(dat["seq_ids"][i]) for i in r}) for k, r in split_rows.items()})
    D = dat["features"].shape[1]

    act_m, res = _train_member(ctx, "action", "transformer", D, cfg.d_model, cfg.d_latent, W["train"], W["val"], 0, cfg.train, 1.0, action_dim=spec.dim, use_query_pose=False)
    if res.status != "DONE":
        return StageOutcome(StageStatus.PAUSED, {"member": "action", "step": res.step}, [f"paused: {res.stop_reason}"])
    pas_m, res = _train_member(ctx, "passive_pose", "transformer", D, cfg.d_model, cfg.d_latent, W["train"], W["val"], 15485863, cfg.train, 1.0)
    if res.status != "DONE":
        return StageOutcome(StageStatus.PAUSED, {"member": "passive_pose", "step": res.step}, [f"paused: {res.stop_reason}"])
    pers, tavg, rpose, ract = Persistence().fit(W["train"]), TemporalAverage().fit(W["train"]), RidgePose().fit(W["train"]), RidgeAction().fit(W["train"])
    ms = ModelSet([act_m])
    data_id = f"sim-calib-{cfg.world_seed}-{cuts[1]}-{cuts[2]}"
    oc = ms.predict(W["calib"])
    rs = ResidualScale().fit(oc["mean"], oc["std"], W["calib"].tx, SplitRole.CALIB, data_id)
    ms.scale, ms.scale_fit_id = rs.scale, data_id
    ms.save(ctx.dir / "world_action")
    ModelSet([pas_m], 1.0, "unscaled").save(ctx.dir / "world_passive_pose")          # reference model; S7's simulator mode uses it for view selection
    ctx.write_json("sim_dataset.json", {"features_sha256": sha256_bytes(np.ascontiguousarray(dat["features"], np.float32).tobytes()), "n_rows": int(len(dat["features"])),
                                        "partition_cuts_episodes": cuts, "seed": int(ctx.seed),
                                        "note": "S7 regenerates this dataset from S6's config and the run seed and refuses to continue if the hash differs"})

    def preds(w: Windows) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        o = ms.predict(w)
        return {"persistence": pers.predict(w), "temporal_average": tavg.predict(w), "ridge_pose": rpose.predict(w), "ridge_action": ract.predict(w),
                "passive_with_target_pose": pas_m.predict_np(w)[:2], "world_model_action": (o["mean"], o["std"])}

    pv = preds(W["val"])
    cands = ("temporal_average", "ridge_pose", "ridge_action")
    val_nll = {b: float(gaussian_nll(*pv[b], W["val"].tx).mean()) for b in cands}
    best_baseline = min(cands, key=lambda b: val_nll[b])
    ev = W["dev"]
    pe = preds(ev)
    oe = ms.predict(ev)
    pe["world_model_action_interval_scaled"] = (oe["mean"], oe["std"] * rs.scale)
    table = evaluate_world_model(pe, ev, reference="persistence", n_boot=cfg.n_boot, seed=ctx.seed)
    nll = {k: gaussian_nll(m, s, ev.tx) for k, (m, s) in pe.items()}
    mse = {k: ((m - ev.tx) ** 2).mean(1) for k, (m, s) in pe.items()}
    skill_pers = _skill(nll["persistence"], nll["world_model_action"], ev.seq, cfg.n_boot, ctx.seed)
    skill_best = _skill(nll[best_baseline], nll["world_model_action"], ev.seq, cfg.n_boot, ctx.seed)
    cov_w = interval_coverage(oe["mean"], oe["std"] * rs.scale, ev.tx, cfg.nominal_level)
    cov_err = cluster_bootstrap_stat(lambda c: abs(float(c.mean()) - cfg.nominal_level), [cov_w], ev.seq, cfg.n_boot, ctx.seed)

    # ---- is the action actually used?  (shuffled / zeroed actions must hurt) ----
    rng = np.random.default_rng(derive_seed("s6-shuffle", ctx.seed))
    perm = rng.permutation(len(ev))
    ablate = {}
    for name, act in (("shuffled", ev.act[perm]), ("zeroed", np.zeros_like(ev.act))):
        o = ms.predict(dataclasses.replace(ev, act=act))
        e = ((o["mean"] - ev.tx) ** 2).mean(1)
        ablate[name] = {"mse_increase": ci_dict(paired_cluster_bootstrap_diff(e, mse["world_model_action"], ev.seq, n_boot=cfg.n_boot, seed=ctx.seed)),
                        "meaning": "mean(MSE with the ablated action - MSE with the true action); positive = the model uses the action"}
    uses_action = bool(ablate["shuffled"]["mse_increase"]["lo"] > 0)
    ctx.write_json("world_action_dev.json", {
        "provenance": "SIMULATED (ControlledViewWorld); no claim transfers to real images or real agents", "table_dev": table, "best_baseline_chosen_on_val": best_baseline, "val_nll": val_nll,
        "skill_vs_persistence_nll": skill_pers, "skill_vs_best_baseline_nll": skill_best,
        "interval": {"nominal": cfg.nominal_level, "scale_fitted_on_calib": rs.scale, "coverage_scaled": float(cov_w.mean()), "abs_error": ci_dict(cov_err)},
        "action_ablation": ablate, "action_used_by_model": uses_action, "audit": audit_info, "windows": leak,
        "partitions_episodes": {k: int(len(set(eps[r]))) for k, r in split_rows.items()}, "test_partition": "none: simulated data, no sealed TEST is drawn in this stage"})
    invariants = {"action_identifiability_audit_passed": bool(audit.identifiable and not audit_neg.identifiable), "no_future_leakage": bool(leak["ok"])}
    gates = {"G6": {"skill_vs_persistence": skill_pers, "skill_vs_best_baseline": skill_best, "interval_coverage_abs_error": ci_dict(cov_err)}}
    claims = [f"scope={ctx.scope}, SIMULATED: action-conditioned NLL skill vs persistence {skill_pers['estimate']:+.4f} [{skill_pers['lo']:+.4f}, {skill_pers['hi']:+.4f}] and vs {best_baseline} "
              f"{skill_best['estimate']:+.4f} [{skill_best['lo']:+.4f}, {skill_best['hi']:+.4f}] on {skill_pers['n_clusters']} simulated dev episodes",
              f"the model {'uses' if uses_action else 'does NOT demonstrably use'} the action: shuffling it changes MSE by {ablate['shuffled']['mse_increase']['estimate']:+.4g} "
              f"[{ablate['shuffled']['mse_increase']['lo']:+.4g}, {ablate['shuffled']['mse_increase']['hi']:+.4g}]",
              "no real action-labelled data exists in this project (B-006): nothing here is evidence about real interventions"]
    notes = [] if uses_action else ["the action-ablation interval does not exclude zero: the action effect is not demonstrated"]
    metrics = {"skill_vs_persistence_nll": skill_pers, "skill_vs_best_baseline_nll": skill_best, "best_baseline": best_baseline, "action_used_by_model": uses_action,
               "action_ablation": ablate, "audit": {"random_identifiable": audit.identifiable, "confounded_flagged": not audit_neg.identifiable},
               "interval_coverage": float(cov_w.mean()), "gates": gates}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)
