"""S3: per-observation reliability (W2) - calibration, ensemble disagreement, error predictor, shift indicator, selective risk, certificates.

Partition discipline (each estimator sees exactly one kind of data; nothing is tuned on the rows it is reported on):

    TRAIN   upstream head, extra ensemble members, shift-detector statistics
    CALIB   calibrator fit (T or per-class scale/bias), shift threshold (quantile), selective-risk threshold proposal
    DEV-A   error predictor fit            (DEV is split BY SEQUENCE into two disjoint halves)
    DEV-B   every number reported here, including the certificates' validation metrics
    TEST    never opened

Claims: the certificates written here are DEVELOPMENT scope with documented-default (UNDERIVED) criteria, and the registry used for the stage's
own evidence records does not accept development certificates, so no record built here can carry a VALIDATED calibration or error-predictor claim.
A FINAL-TEST certificate needs the gate vault (G3) and the sealed TEST partition and is out of scope for a stage run.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..api.records import RecordFactory
from ..core.errors import StageBlocked
from ..core.hashing import sha256_obj
from ..core.provenance import MaskSource, ReliabilityStatus, SplitRole
from ..core.seed import derive_seed
from ..core.types import CalibrationInfo
from ..evidence.integrator import IntegratorConfig, integrate_set
from ..evidence.dependence import DependenceModel
from ..perception import train_semantic_head
from ..reliability.calibrators import CalibrationData, TemperatureScaler, VectorScaler, calibrator_to_dict
from ..reliability.certificate import CertificateCriteria, Criterion, ReliabilityRegistry, certify
from ..reliability.ensemble import DeepEnsemble
from ..reliability.error_predictor import descriptor_matrix, fit_error_predictor
from ..reliability.metrics import (aurc, aurc_optimal, auroc, calibration_report, ece_with_ci, reliability_curve, softmax)
from ..reliability.selective import select_threshold_for_risk
from ..reliability.shift import fit_shift_detector
from ..evaluation.stats import CI, cluster_bootstrap_ci
from .common import (cluster_bootstrap_stat, clusters_of, load_data, load_logits, role_indices, select_features, split_halves, stage_config_of)
from .configs import ReliabilityConfig, train_config
from .context import StageContext, StageOutcome, StageStatus
from .stage_perception import _SMOKE_TRAIN, load_head


def seq_set_id(vd, idx: np.ndarray, tag: str) -> str:
    """Identity of a row subset by its SEQUENCES (what a certificate's fit/validation data ids must distinguish)."""
    return sha256_obj([tag, sorted({vd.seq_ids[i] for i in idx})])[:16]


def head_inputs(ctx: StageContext, vd, which: str):
    """The feature matrix and the trained head whose logits S3 certifies (S1: global features, S2: mask-pooled object features)."""
    if which == "S1":
        X = select_features(vd, stage_config_of(ctx, "S1")["feature"])
        return X, load_head(ctx, "S1", "head")
    return ctx.load_npy("S2", "object_features.npy"), load_head(ctx, "S2", "head_obj")


def row_quality_visibility(ctx: StageContext, vd, which: str) -> Tuple[np.ndarray, np.ndarray]:
    n = len(vd)
    q = np.ones(n) if vd.quality is None else np.asarray(vd.quality, float)
    if which == "S2":
        vis = ctx.load_npy("S2", "visibility.npy").astype(float)
    else:
        vis = np.ones(n) if vd.visibility is None else np.asarray(vd.visibility, float)
    return np.clip(q, 0, 1), np.clip(vis, 0, 1)


def _risk_stat(err: np.ndarray, acc: np.ndarray) -> float:
    n = float(acc.sum())
    return float((err * acc).sum() / n) if n > 0 else float("nan")


def _ci_d(ci: CI) -> Dict[str, float]:
    return ci.to_dict()


def _cert_summary(c) -> Dict[str, Any]:
    """Certificate content without the wall-clock timestamp and the id derived from it, so that the stage output is bit-reproducible."""
    return {"kind": c.kind, "passed": c.passed, "scope": c.scope, "criteria_hash": c.criteria_hash, "criteria_derivation": c.criteria_derivation,
            "criteria": c.criteria, "results": list(c.results), "n_samples": c.n_samples, "n_clusters": c.n_clusters, "metrics": c.metrics,
            "params_hash": c.params_hash, "validation_role": c.validation_role, "validation_data_id": c.validation_data_id,
            "fit_data_id": c.fit_data_id, "limitations": list(c.limitations)}


def run_s3(ctx: StageContext) -> StageOutcome:
    cfg: ReliabilityConfig = ctx.cfg                    # type: ignore[assignment]
    which = cfg.logits_from
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    tr, dv, ca = ix[SplitRole.TRAIN], ix[SplitRole.DEV], ix[SplitRole.CALIB]
    y, C = vd.labels, vd.classes.n
    if len(ca) == 0:
        raise StageBlocked("S3 needs CALIB sequences (the calibrator and thresholds are fitted there)")
    dv_a, dv_b = split_halves(vd, dv, "s3-dev")
    for name, h in (("DEV-A", dv_a), ("DEV-B", dv_b)):
        if len({vd.seq_ids[i] for i in h}) < cfg.min_clusters_per_half:
            raise StageBlocked(f"S3 needs at least {cfg.min_clusters_per_half} DEV sequences in each half; {name} has "
                               f"{len({vd.seq_ids[i] for i in h})} (DEV has {len({vd.seq_ids[i] for i in dv})})")
    logits = load_logits(ctx, which)
    X, head0 = head_inputs(ctx, vd, which)
    q_all, vis_all = row_quality_visibility(ctx, vd, which)
    cl_b, cl_ca = clusters_of(vd, dv_b), clusters_of(vd, ca)
    notes: List[str] = []
    calib_id, deva_id, devb_id = seq_set_id(vd, ca, "calib"), seq_set_id(vd, dv_a, "dev-a"), seq_set_id(vd, dv_b, "dev-b")
    model_id = f"rhan-{which}-head:{ctx.layout.digest_of(which)}"
    space_id = vd.classes.space_id
    n_boot = cfg.n_boot

    # ------------------------------------------------------------------ ensemble (epistemic descriptor); members train on TRAIN only
    members = [head0]
    for i in range(1, cfg.ensemble_members):
        tc = train_config(f"S3-ens{i}", ctx.seed, cfg.ensemble_train, **_SMOKE_TRAIN)
        tc = dataclasses.replace(tc, seed=tc.seed + 1000 * i)
        hc = dataclasses.replace(head0.cfg)                                   # same architecture as the certified head
        m, res = train_semantic_head(X[tr], y[tr], X[dv_a], y[dv_a], hc, tc, ctx.dir / "ckpt_ens" / f"member_{i}", session=ctx.session, store=ctx.store)
        if res.status != "DONE":
            return StageOutcome(StageStatus.PAUSED, {"stage": f"ensemble_member_{i}", "step": res.step}, [f"paused: {res.stop_reason}"])
        members.append(m)
    for i, m in enumerate(members[1:], start=1):
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, ctx.dir / f"ens_member_{i}.pt")
    ctx.write_json("ensemble.json", {"n_members": len(members), "member0": f"upstream {which} head (unchanged)", "head_config": head0.cfg.to_dict(),
                                     "note": "members share the frozen encoder and training rows: disagreement is head-level only (stated limitation)"})
    ens = DeepEnsemble(members)
    pred = ens.predict(X)
    epistemic = pred["epistemic"]

    # ------------------------------------------------------------------ calibrators (CALIB); the primary was pre-specified in the config
    cal_data = CalibrationData(logits[ca], y[ca], SplitRole.CALIB, calib_id, cl_ca)
    temp, vec = TemperatureScaler().fit(cal_data), VectorScaler().fit(cal_data)
    primary = temp if cfg.calibrator == "temperature" else vec
    ctx.write_json("calibrator.json", calibrator_to_dict(primary))
    ctx.write_json("calibrator_diagnostic.json", calibrator_to_dict(vec if primary is temp else temp))
    probs_raw, probs_cal = softmax(logits), primary.apply(logits)
    nb = int(max(3, min(cfg.ece_bins, len(dv_b) // 10)))
    rep: Dict[str, Dict[str, CI]] = {"raw_softmax": calibration_report(probs_raw[dv_b], y[dv_b], cl_b, nb, n_boot, ctx.seed),
                                     "temperature": calibration_report(temp.apply(logits)[dv_b], y[dv_b], cl_b, nb, n_boot, ctx.seed, probs_raw[dv_b]),
                                     "vector": calibration_report(vec.apply(logits)[dv_b], y[dv_b], cl_b, nb, n_boot, ctx.seed, probs_raw[dv_b])}
    conf_b, corr_b = probs_cal[dv_b].max(1), (probs_cal[dv_b].argmax(1) == y[dv_b]).astype(float)
    curve = reliability_curve(conf_b, corr_b, n_bins=min(10, max(3, len(dv_b) // 10)))
    calib_metrics = {k: {m: _ci_d(ci) for m, ci in v.items()} for k, v in rep.items()}

    # ------------------------------------------------------------------ shift indicator: TRAIN statistics, CALIB threshold, DEV-B check
    sd = fit_shift_detector(X[tr], y[tr], SplitRole.TRAIN)
    sd.calibrate_threshold(X[ca], SplitRole.CALIB, cfg.shift_quantile)
    sd.save(ctx.dir)
    ood_all = sd.score(X)
    rng = np.random.default_rng(derive_seed("s3-shift", ctx.seed))
    shifted = X[dv_b] + rng.normal(size=X[dv_b].shape) * X[tr].std(0) * cfg.shift_sigma
    s_clean, s_shift = sd.score(X[dv_b]), sd.score(shifted)
    sc2, lab2, cl2 = np.concatenate([s_clean, s_shift]), np.r_[np.zeros(len(dv_b)), np.ones(len(dv_b))], np.concatenate([cl_b, cl_b])
    shift_auc = cluster_bootstrap_stat(lambda s, l: auroc(s, l), [sc2, lab2], cl2, n_boot, ctx.seed)
    shift_metrics = {"auroc_simulated_additive_noise": _ci_d(shift_auc),
                     "false_positive_rate_at_threshold": _ci_d(cluster_bootstrap_ci(sd.flag(X[dv_b]).astype(float), cl_b, n_boot=n_boot, seed=ctx.seed)),
                     "detection_rate_at_threshold": _ci_d(cluster_bootstrap_ci(sd.flag(shifted).astype(float), cl_b, n_boot=n_boot, seed=ctx.seed)),
                     "threshold": sd.threshold, "threshold_quantile_on_calib": cfg.shift_quantile, "shift_sigma": cfg.shift_sigma,
                     "shift_kind": "SIMULATED additive Gaussian noise on the feature vector (in units of per-dimension TRAIN std)",
                     "not_tested": "semantic novelty (unseen classes), natural covariate shift, adversarial inputs"}
    ctx.write_json("shift_metrics.json", shift_metrics)

    # ------------------------------------------------------------------ error predictor (DEV-A) and selective risk (threshold on CALIB, verified on DEV-B)
    correct_all = (probs_cal.argmax(1) == y).astype(float)
    D_all = descriptor_matrix(probs_cal, epistemic, ood_all, q_all, vis_all)
    n_err_a, n_cor_a = int((correct_all[dv_a] == 0).sum()), int((correct_all[dv_a] == 1).sum())
    ep = None
    p_correct = np.full(len(vd), np.nan)
    ep_report: Dict[str, Any]
    if min(n_err_a, n_cor_a) >= 3:
        ep = fit_error_predictor(D_all[dv_a], correct_all[dv_a], SplitRole.DEV, deva_id, cfg.ep_l2)
        p_correct = ep.predict(D_all)
        ctx.write_json("error_predictor.json", ep.to_dict())
        ep_report = {"status": "FITTED_ON_DEV_A", "n_fit_rows": int(len(dv_a)), "n_fit_errors": n_err_a}
    else:
        ctx.write_json("error_predictor.json", {"status": "SKIPPED", "reason": f"DEV-A has {n_err_a} errors and {n_cor_a} correct rows (need >= 3 of each)"})
        notes.append(f"error predictor SKIPPED: DEV-A has {n_err_a} errors / {n_cor_a} correct rows; p_correct stays unset, selective prediction falls back to the calibrated max-probability")
        ep_report = {"status": "SKIPPED", "n_fit_errors": n_err_a, "n_fit_correct": n_cor_a}
    score_all = p_correct if ep is not None else probs_cal.max(1)
    maxprob_all = probs_cal.max(1)
    err_b = 1.0 - correct_all[dv_b]
    if ep is not None:
        ep_report["auroc_p_correct"] = _ci_d(cluster_bootstrap_stat(lambda s, c: auroc(s, c), [score_all[dv_b], correct_all[dv_b]], cl_b, n_boot, ctx.seed))
        ep_report["auroc_max_prob"] = _ci_d(cluster_bootstrap_stat(lambda s, c: auroc(s, c), [maxprob_all[dv_b], correct_all[dv_b]], cl_b, n_boot, ctx.seed))
        ep_report["auroc_gain_vs_max_prob"] = _ci_d(cluster_bootstrap_stat(lambda s, m, c: auroc(s, c) - auroc(m, c),
                                                                        [score_all[dv_b], maxprob_all[dv_b], correct_all[dv_b]], cl_b, n_boot, ctx.seed))
        ep_report["p_correct_ece"] = _ci_d(ece_with_ci(score_all[dv_b], correct_all[dv_b], cl_b, nb, n_boot, ctx.seed))
    ep_report["aurc_score"] = _ci_d(cluster_bootstrap_stat(lambda s, c: aurc(s, c), [score_all[dv_b], correct_all[dv_b]], cl_b, n_boot, ctx.seed))
    ep_report["aurc_max_prob"] = _ci_d(cluster_bootstrap_stat(lambda s, c: aurc(s, c), [maxprob_all[dv_b], correct_all[dv_b]], cl_b, n_boot, ctx.seed))
    ep_report["aurc_oracle_ranker"] = float(aurc_optimal(correct_all[dv_b]))
    # (a) risk read at a fixed coverage: the threshold is the (1 - coverage) quantile of CALIB scores
    thr_cov = float(np.quantile(score_all[ca], 1.0 - cfg.target_coverage))
    acc_b = (score_all[dv_b] >= thr_cov).astype(float)
    risk_at_cov = cluster_bootstrap_stat(_risk_stat, [err_b, acc_b], cl_b, n_boot, ctx.seed)
    cov_b = cluster_bootstrap_ci(acc_b, cl_b, n_boot=n_boot, seed=ctx.seed)
    # (b) risk-controlled threshold (fixed-sequence Clopper-Pearson on CALIB), then checked on DEV-B
    rc = select_threshold_for_risk(score_all[ca], correct_all[ca], cfg.target_risk, cfg.delta, cl_ca, min_accepted=int(min(20, max(5, len(ca) // 5))))
    sel: Dict[str, Any] = {"target_coverage": cfg.target_coverage, "threshold_at_target_coverage": thr_cov,
                           "risk_at_target_coverage_dev_b": _ci_d(risk_at_cov), "coverage_at_threshold_dev_b": _ci_d(cov_b),
                           "risk_controlled": {"target_risk": cfg.target_risk, "delta": cfg.delta, "threshold": rc.threshold, "calib_coverage": rc.coverage,
                                               "calib_risk_upper_bound": rc.risk_upper_bound, "design_effect": rc.design_effect, "note": rc.note}}
    risk_rc: Optional[CI] = None
    if rc.threshold is not None:
        acc_rc = (score_all[dv_b] >= rc.threshold).astype(float)
        risk_rc = cluster_bootstrap_stat(_risk_stat, [err_b, acc_rc], cl_b, n_boot, ctx.seed)
        sel["risk_controlled"]["dev_b_risk"] = _ci_d(risk_rc)
        sel["risk_controlled"]["dev_b_coverage"] = _ci_d(cluster_bootstrap_ci(acc_rc, cl_b, n_boot=n_boot, seed=ctx.seed))
        sel["risk_controlled"]["dev_b_risk_exceeds_target"] = bool(risk_rc.estimate > cfg.target_risk)
    else:
        notes.append("risk-controlled threshold unattainable on CALIB at the configured target risk: the proposal is 'abstain on everything'")
    ctx.write_json("selective.json", sel)

    # ------------------------------------------------------------------ certificates: criteria frozen first, estimators fitted elsewhere, metrics from DEV-B
    work = ctx.dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    reg_path = work / "registry_dev.json"
    if reg_path.exists():
        reg_path.unlink()                               # the stage recomputes its certificates; never accumulate stale ones across resumes
    dev_reg = ReliabilityRegistry(reg_path, accept_development=False)
    certs: Dict[str, Any] = {}
    deriv = "documented-default-UNDERIVED"
    c_cal = CertificateCriteria("calibration-default", "calibration", (Criterion("ece", "<=", cfg.max_ece), Criterion("nll_minus_raw_nll", "<=", 0.0)),
                                cfg.cert_min_samples, cfg.cert_min_clusters, deriv)
    dev_reg.freeze(c_cal)
    cert_cal = certify(c_cal, dev_reg, model_id=model_id, label_space_id=space_id, params_hash=primary.params_hash(),
                       metrics={"ece": rep["temperature" if primary is temp else "vector"]["ece"],
                                "nll_minus_raw_nll": rep["temperature" if primary is temp else "vector"]["nll_minus_raw_nll"]},
                       n_samples=len(dv_b), n_clusters=len(set(cl_b)), validation_role=SplitRole.DEV, validation_data_id=devb_id, fit_data_id=calib_id)
    certs["calibration"] = _cert_summary(cert_cal)
    if ep is not None:
        c_ep = CertificateCriteria("error-predictor-default", "error_predictor", (Criterion("p_correct_ece", "<=", cfg.max_ece), Criterion("auroc_gain_vs_max_prob", ">=", 0.0)),
                                   cfg.cert_min_samples, cfg.cert_min_clusters, deriv)
        dev_reg.freeze(c_ep)
        ci = lambda k: CI(**ep_report[k])               # noqa: E731
        cert_ep = certify(c_ep, dev_reg, model_id=model_id, label_space_id=space_id, params_hash=ep.params_hash(),
                          metrics={"p_correct_ece": ci("p_correct_ece"), "auroc_gain_vs_max_prob": ci("auroc_gain_vs_max_prob")},
                          n_samples=len(dv_b), n_clusters=len(set(cl_b)), validation_role=SplitRole.DEV, validation_data_id=devb_id, fit_data_id=deva_id)
        certs["error_predictor"] = _cert_summary(cert_ep)
    if risk_rc is not None:
        c_sel = CertificateCriteria("selective-default", "selective", (Criterion("selective_risk", "<=", cfg.target_risk),), cfg.cert_min_samples,
                                    cfg.cert_min_clusters, deriv)
        dev_reg.freeze(c_sel)
        cert_sel = certify(c_sel, dev_reg, model_id=model_id, label_space_id=space_id, params_hash=sha256_obj(["selective", rc.threshold, which])[:32],
                           metrics={"selective_risk": risk_rc}, n_samples=len(dv_b), n_clusters=len(set(cl_b)), validation_role=SplitRole.DEV,
                           validation_data_id=devb_id, fit_data_id=calib_id)
        certs["selective"] = _cert_summary(cert_sel)
    ctx.write_json("certificates.json", {"scope_note": "DEVELOPMENT scope, documented-default criteria: these certificates never validate a claim in a production registry",
                                         "certificates": certs})
    # what each kind of registry would make of the calibration certificate (the dev-accepting one exists only to show the contrast)
    open_reg = ReliabilityRegistry(None, accept_development=True)
    open_reg.register(cert_cal)
    st_prod = dev_reg.status_for("calibration", model_id, space_id, primary.params_hash())[0]
    st_open = open_reg.status_for("calibration", model_id, space_id, primary.params_hash())[0]

    # ------------------------------------------------------------------ invariants, checked behaviourally on real records of this run
    mask_source = MaskSource.PREDICTED if which == "S2" else MaskSource.NONE
    fac = RecordFactory(vd.classes, model_id, vd.encoder_id or "unknown", primary, dev_reg, mask_source, vd.source,
                        "file_bytes" if vd.source == "feature-store" else "synthetic_id")
    probe_rows = dv_b[: min(24, len(dv_b))]
    recs = [fac.make(logits[i], vd.seq_ids[i], int(vd.frame_ids[i]), vd.image_ids[i], camera=vd.cameras[i], visibility=vis_all[i], quality=q_all[i],
                     epistemic=float(epistemic[i]), ood_score=float(ood_all[i]), p_correct=None if ep is None else float(p_correct[i])) for i in probe_rows]
    forged = CalibrationInfo(primary.method, primary.params_hash(), ReliabilityStatus.VALIDATED, "forged-certificate-id")
    no_claim = (all((not r.scores.is_calibrated) or dev_reg.verify_calibration_info(r.scores.calibration, model_id, space_id) for r in recs)
                and all(r.scores.calibration is not None and r.scores.calibration.status == ReliabilityStatus.UNVALIDATED for r in recs)
                and not dev_reg.verify_calibration_info(forged, model_id, space_id))
    # confidence descriptors must not move the belief: same logits, different p_correct / epistemic / ood => identical integration
    dep, icfg = DependenceModel(), IntegratorConfig()
    same = True
    for i in probe_rows[:6]:
        a = fac.make(logits[i], vd.seq_ids[i], int(vd.frame_ids[i]), vd.image_ids[i], camera=vd.cameras[i], visibility=1.0, quality=1.0,
                     epistemic=0.0, ood_score=0.0, p_correct=0.99)
        b = fac.make(logits[i], vd.seq_ids[i], int(vd.frame_ids[i]), vd.image_ids[i], camera=vd.cameras[i], visibility=1.0, quality=1.0,
                     epistemic=5.0, ood_score=9.0, p_correct=0.01)
        same &= integrate_set([a], dep, icfg, C).belief_hash == integrate_set([b], dep, icfg, C).belief_hash
    invariants = {"no_calibrated_claim_without_certificate": bool(no_claim), "confidence_never_converted_to_likelihood_ratio": bool(same)}

    # ------------------------------------------------------------------ per-row descriptors for S4 / the system
    ctx.save_npy("epistemic.npy", epistemic)
    ctx.save_npy("ood_score.npy", ood_all)
    ctx.save_npy("p_correct.npy", p_correct)
    ctx.write_json("calibration_dev.json", {"split": "DEV-B", "n_rows": int(len(dv_b)), "n_clusters": int(len(set(cl_b))), "n_bins": nb, "primary": cfg.calibrator,
                                            "T": temp.T, "metrics": calib_metrics, "reliability_curve_primary": {k: np.round(v, 6).tolist() for k, v in curve.items()}})
    gates = {"G3": {"ece": _ci_d(rep["temperature" if primary is temp else "vector"]["ece"]),
                    "selective_risk_at_target_coverage": _ci_d(risk_at_cov), "shift_detector_auroc": _ci_d(shift_auc)}}
    metrics = {"calibration_dev_b": calib_metrics, "primary_calibrator": cfg.calibrator, "temperature": temp.T, "error_predictor": ep_report, "selective": sel,
               "shift": shift_metrics, "ensemble": {"members": len(members), "mean_epistemic_dev_b": float(epistemic[dv_b].mean())},
               "certificate_outcomes": {k: {"passed": v["passed"], "scope": v["scope"], "failed_criteria": [r["metric"] for r in v["results"] if not r["passed"]]}
                                        for k, v in certs.items()},
               "registry_resolution": {"production_style_registry": st_prod.value, "development_accepting_registry": st_open.value},
               "model_id": model_id, "split_sizes": {"calib_rows": int(len(ca)), "dev_a_rows": int(len(dv_a)), "dev_b_rows": int(len(dv_b)),
                                                     "dev_b_clusters": int(len(set(cl_b)))}, "gates": gates}
    claims = [f"scope={ctx.scope}: calibrator ({cfg.calibrator}) fitted on CALIB sequences, evaluated on disjoint DEV-B sequences; every certificate is DEVELOPMENT scope "
              f"with documented-default criteria and does not validate any claim (production-style registry resolves to {st_prod.value})",
              "p_correct, epistemic and shift scores are UNVALIDATED descriptors"]
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)
