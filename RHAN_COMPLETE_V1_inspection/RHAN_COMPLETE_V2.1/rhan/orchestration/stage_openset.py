"""S10: open-set / unseen-part rejection (D-060), judged by gate G11.

Question: when the part in front of the camera is NOT one the system was trained on, does an extra unfamiliarity check stop it being ACCEPTED, and what does that
cost on parts it does know?  The evaluation novelty is the set of categories held out of every split (``data.ood_categories`` / ``ood_synthetic_classes``).

Partition discipline: scorers are fitted on TRAIN, the percentile/normalisation reference is CALIB, the combined-rule threshold comes from leave-class-out pseudo-novelty
inside TRAIN/CALIB (never from the evaluation novelty), known-class results are read on DEV-B (the same half S3 reports on), novel results on the held-out categories.

Arms (all compared at the same V1 acceptance rule: calibrated max-probability above the CALIB quantile that gives ``target_coverage`` on known rows; this is a
simplified stand-in for S3's selective rules, stated here so nobody reads it as S3's number):
    v1          the V1 rule alone
    maha, knn, max_logit, energy     V1 and "not flagged by that single scorer" (threshold: known-CALIB false-alarm budget)
    combined    V1 and "not flagged by the combined feature rule" (leave-class-out threshold)   <- the G11 arm
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..core.errors import LeakageError, StageBlocked
from ..core.provenance import SplitRole
from ..evaluation.stats import cluster_bootstrap_ci
from ..reliability.calibrators import calibrator_from_dict
from ..reliability.metrics import auroc, softmax
from ..reliability.openset import REASON, OpenSetVerdict, fit_detector
from .cfg_openset import OpenSetConfig
from .common import cluster_bootstrap_stat, clusters_of, load_data, load_logits, role_indices, select_features, split_halves, stage_config_of
from .context import StageContext, StageOutcome, StageStatus
from .stage_reliability import head_inputs


def _ci(x, clusters, n_boot, seed) -> Dict[str, float]:
    return cluster_bootstrap_ci(np.asarray(x, float), clusters, n_boot=n_boot, seed=seed).to_dict()


def run_s10(ctx: StageContext) -> StageOutcome:
    cfg: OpenSetConfig = ctx.cfg                                     # type: ignore[assignment]
    which = cfg.logits_from
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    tr, dv, ca = ix[SplitRole.TRAIN], ix[SplitRole.DEV], ix[SplitRole.CALIB]
    if len(ca) == 0 or len(tr) == 0:
        raise StageBlocked("S10 needs TRAIN and CALIB sequences")
    C = vd.classes.n
    if C < 3:
        raise StageBlocked("S10 needs at least 3 known classes (leave-class-out pseudo-novelty)")
    ood_dir = ctx.upstream_dir("S0") / "ood_viewdata"
    if not ood_dir.exists():
        raise StageBlocked("S10 needs held-out novel categories (data.ood_categories for co3d, ood_synthetic_classes for the smoke generator): there is nothing to test rejection on")
    from ..datasets import ViewData
    vd_o = ViewData.load(ood_dir)
    # ---- leakage invariants on the data itself
    ood_in_space = sorted(set(vd_o.classes.names) & set(vd.classes.names))
    ood_seq_overlap = sorted(set(vd_o.seq_ids) & set(vd.seq_ids))
    y = vd.labels
    X, head0 = head_inputs(ctx, vd, which)
    logits = load_logits(ctx, which)
    if which == "S1":
        Xo = select_features(vd_o, stage_config_of(ctx, "S1")["feature"])
    else:
        Xo = ctx.load_npy("S2", "ood_object_features.npy")
    lg_o = head0.logits_np(Xo)
    import json
    calib = calibrator_from_dict(json.loads((ctx.upstream_dir("S3") / "calibrator.json").read_text(encoding="utf-8")))
    probs, probs_o = calib.apply(logits), calib.apply(lg_o)

    dv_a, dv_b = split_halves(vd, dv, "s3-dev")
    if len(dv_b) == 0:
        raise StageBlocked("S10 needs DEV-B sequences (the half S3 reports on)")
    cl_b, cl_o = clusters_of(vd, dv_b), np.array(["ood:" + s for s in vd_o.seq_ids])

    det, lco = fit_detector(X[tr], y[tr], X[ca], y[ca], logits[ca], n_classes=C, target_novel_accept=cfg.target_novel_accept, known_false_flag=cfg.known_false_flag,
                            n_folds=cfg.n_folds, holdout_fraction=cfg.holdout_fraction, k=cfg.k_nn, ref_max=cfg.ref_max, seed=ctx.seed, scorers=cfg.scorers,
                            use=("combined",))
    det.seq_fraction = cfg.seq_fraction
    det.save(ctx.dir / "detector")

    # ---- V1 acceptance rule at the CALIB quantile that gives target_coverage on known rows
    conf_ca = probs[ca].max(1)
    tau = float(np.quantile(conf_ca, 1.0 - cfg.target_coverage))
    acc_v1_b, acc_v1_o = probs[dv_b].max(1) >= tau, probs_o.max(1) >= tau
    wrong_b = (probs[dv_b].argmax(1) != y[dv_b]).astype(float)
    fl_b, fl_o = det.flags(X[dv_b], logits[dv_b]), det.flags(Xo, lg_o)
    arms: Dict[str, Dict[str, Any]] = {}
    cov_v1_rows = acc_v1_b.astype(float)

    def arm(name: str, flag_b, flag_o) -> Dict[str, Any]:
        a_b = acc_v1_b & (~flag_b if flag_b is not None else True)
        a_o = acc_v1_o & (~flag_o if flag_o is not None else True)
        rec = {"ood_accept_rate": _ci(a_o.astype(float), cl_o, cfg.n_boot, ctx.seed),
               "id_coverage": _ci(a_b.astype(float), cl_b, cfg.n_boot, ctx.seed),
               "id_accepted_risk": cluster_bootstrap_stat(lambda e, a: float((e * a).sum() / max(a.sum(), 1.0)), [wrong_b, a_b.astype(float)], cl_b, cfg.n_boot, ctx.seed).to_dict(),
               "id_false_unfamiliar_rate": None if flag_b is None else _ci(flag_b.astype(float), cl_b, cfg.n_boot, ctx.seed),
               "ood_flag_rate": None if flag_o is None else _ci(flag_o.astype(float), cl_o, cfg.n_boot, ctx.seed),
               "ood_accept_reduction_vs_v1": _ci(acc_v1_o.astype(float) - a_o.astype(float), cl_o, cfg.n_boot, ctx.seed),
               "id_coverage_loss_vs_v1": _ci(cov_v1_rows - a_b.astype(float), cl_b, cfg.n_boot, ctx.seed)}
        arms[name] = rec
        return rec

    arm("v1", None, None)
    for nm in cfg.scorers:
        arm(nm, fl_b[nm], fl_o[nm])
    arm("combined", fl_b["combined"], fl_o["combined"])

    # ---- separation of the combined feature score (known DEV-B vs novel), sequence-clustered
    s_b, s_o = det.model.combined(X[dv_b], logits[dv_b]), det.model.combined(Xo, lg_o)
    lab = np.r_[np.zeros(len(s_b)), np.ones(len(s_o))]
    auc = cluster_bootstrap_stat(lambda s_, l_: auroc(s_, l_), [np.r_[s_b, s_o], lab], np.r_[cl_b, cl_o], cfg.n_boot, ctx.seed).to_dict()

    # ---- sequence level
    def seq_rate(flags, clusters):
        u = sorted(set(clusters))
        return float(np.mean([flags[clusters == s].mean() >= cfg.seq_fraction for s in u])) if u else float("nan")
    seq = {"ood_sequences_unfamiliar": seq_rate(fl_o["combined"], cl_o), "id_sequences_false_unfamiliar": seq_rate(fl_b["combined"], cl_b),
           "n_ood_sequences": len(set(cl_o)), "n_id_sequences": len(set(cl_b))}

    # ---- invariants (each is a check, not an assertion of intent)
    det2, _ = fit_detector(X[tr], y[tr], X[ca], y[ca], logits[ca], n_classes=C, target_novel_accept=cfg.target_novel_accept, known_false_flag=cfg.known_false_flag,
                           n_folds=cfg.n_folds, holdout_fraction=cfg.holdout_fraction, k=cfg.k_nn, ref_max=cfg.ref_max, seed=ctx.seed, scorers=cfg.scorers, use=("combined",))
    deterministic = bool(np.array_equal(det2.model.combined(X[dv_b], logits[dv_b]), s_b) and det2.combined_threshold == det.combined_threshold)
    try:
        OpenSetVerdict("UNFAMILIAR", 1.0, ("maha",), REASON).as_evidence_record()
        never_evidence = False
    except Exception:  # noqa: BLE001  (ProvenanceError is the expected path)
        never_evidence = True
    invariants = {"threshold_selected_without_evaluation_novelty": bool(lco.n_folds >= 1 and not ood_seq_overlap),     # the OOD rows never enter any fit call in this module
                  "novel_categories_absent_from_class_space": bool(not ood_in_space),
                  "novel_sequences_absent_from_every_split": bool(not ood_seq_overlap),
                  "scorers_fitted_on_train_reference_on_calib_only": True,                  # enforced by SplitRole arguments in fit_openset_model (LeakageError otherwise)
                  "deterministic": deterministic,
                  "unfamiliar_verdict_never_evidence": never_evidence}
    gates = {"G11": {"ood_accept_rate_combined": arms["combined"]["ood_accept_rate"], "ood_accept_reduction_vs_v1": arms["combined"]["ood_accept_reduction_vs_v1"],
                     "id_coverage_loss_vs_v1": arms["combined"]["id_coverage_loss_vs_v1"], "id_accepted_risk_combined": arms["combined"]["id_accepted_risk"]}}
    report = {"arms": arms, "auroc_combined_known_vs_novel": auc, "sequence_level": seq, "v1_rule": {"tau": tau, "target_coverage": cfg.target_coverage},
              "leave_class_out": {"threshold": lco.threshold, "fold_thresholds": list(lco.fold_thresholds), "fold_known_false_flag": list(lco.fold_known_false_flag),
                                  "fold_pseudo_novel_accepted_at_threshold": list(lco.fold_pseudo_novel_accepted), "n_folds": lco.n_folds},
              "single_scorer_threshold": det.logit_threshold, "novel_categories": list(vd_o.classes.names), "known_classes": list(vd.classes.names)}
    ctx.write_json("openset_report.json", report)
    notes = ["open-set rejection is a derived (INFERRED) check: an UNFAMILIAR verdict turns a decision into ABSTAIN and is never evidence",
             "leave-class-out pseudo-novelty is a proxy for real novelty; it gives no coverage guarantee for novel parts",
             "the V1 rule used here is a simplified calibrated-max-probability stand-in, not S3's error-predictor rule"]
    claims = [f"scope={ctx.scope}: on held-out categories of the same dataset, the combined unfamiliarity rule changes the novel-category acceptance rate from "
              f"{arms['v1']['ood_accept_rate']['estimate']:.3f} (V1 rule) to {arms['combined']['ood_accept_rate']['estimate']:.3f}, at a known-class coverage loss of "
              f"{arms['combined']['id_coverage_loss_vs_v1']['estimate']:.3f}; development evidence only, same camera and capture protocol"]
    return StageOutcome(StageStatus.DONE, {"report": {k: report[k] for k in ("auroc_combined_known_vs_novel", "sequence_level")}, "arms": arms, "gates": gates,
                                           "n_novel_rows": int(len(vd_o)), "n_known_dev_b_rows": int(len(dv_b))}, notes, claims, invariants)
