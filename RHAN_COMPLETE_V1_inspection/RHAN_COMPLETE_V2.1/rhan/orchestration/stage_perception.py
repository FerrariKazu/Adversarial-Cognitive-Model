"""S1 (semantic head on global features) and S2 (object-centric representation + object head).

Partition discipline: TRAIN fits, DEV selects (early stopping) and is the only split these stages report on; CALIB and TEST rows are scored
(logits for every row are saved, because later stages need them) but their labels are never used here.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch

from ..core.provenance import SplitRole
from ..core.seed import derive_seed
from ..datasets import ViewData
from ..evaluation.stats import cluster_bootstrap_ci
from ..objects import ObjectPipeline, PredictedMaskProvider, train_mask_head
from ..objects.compare import compare_representations
from ..objects.encoder import ObjectEncoderConfig, camera_pose_features, train_object_encoder
from ..objects.mask_head import mask_iou
from ..objects.masks import FullImageMaskProvider
from ..perception import HeadConfig, train_semantic_head
from ..perception.heads import SemanticHead
from ..perception.probe import fit_linear_probe, nearest_class_mean_logits
from ..reliability.metrics import nll_per_item, softmax
from .common import clusters_of, load_data, role_indices, select_features
from .configs import ObjectsConfig, SemanticConfig, train_config
from .context import StageContext, StageOutcome, StageStatus

_SMOKE_TRAIN = dict(max_steps=300, batch_size=64, lr=3e-3, warmup_steps=10, eval_every_steps=50, checkpoint_every_steps=50, log_every_steps=50,
                    amp=False, ddp="off")


def save_head(ctx: StageContext, prefix: str, model: SemanticHead) -> List[str]:
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ctx.dir / f"{prefix}.pt")
    ctx.write_json(f"{prefix}_config.json", model.cfg.to_dict())
    return [f"{prefix}.pt", f"{prefix}_config.json"]


def load_head(ctx: StageContext, stage_id: str, prefix: str) -> SemanticHead:
    d = ctx.upstream_dir(stage_id)
    import json
    cfg = HeadConfig.from_dict(json.loads((d / f"{prefix}_config.json").read_text(encoding="utf-8")))
    m = SemanticHead(cfg)
    m.load_state_dict(torch.load(d / f"{prefix}.pt", map_location="cpu", weights_only=True))
    return m.eval()


def _dev_report(logits: np.ndarray, y: np.ndarray, clusters, n_boot: int, seed: int) -> Dict[str, Any]:
    acc = cluster_bootstrap_ci((logits.argmax(1) == y).astype(float), clusters, n_boot=n_boot, seed=seed)
    nll = cluster_bootstrap_ci(nll_per_item(softmax(logits), y), clusters, n_boot=n_boot, seed=seed)
    return {"accuracy": acc.to_dict(), "nll": nll.to_dict()}


# ------------------------------------------------------------------------------------------------------------------ S1
def run_s1(ctx: StageContext) -> StageOutcome:
    cfg: SemanticConfig = ctx.cfg                       # type: ignore[assignment]
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    X, y, C = select_features(vd, cfg.feature), vd.labels, vd.classes.n
    tr, dv = ix[SplitRole.TRAIN], ix[SplitRole.DEV]
    hc = HeadConfig(in_dim=X.shape[1], n_classes=C, kind=cfg.head_kind, hidden=cfg.hidden, dropout=cfg.dropout, label_smoothing=cfg.label_smoothing)
    tc = train_config("S1-head", ctx.seed, cfg.train, **_SMOKE_TRAIN)
    head, res = train_semantic_head(X[tr], y[tr], X[dv], y[dv], hc, tc, ctx.dir / "ckpt_head", session=ctx.session, store=ctx.store)
    if res.status != "DONE":
        return StageOutcome(StageStatus.PAUSED, {"step": res.step}, [f"paused: {res.stop_reason}"])
    logits = head.logits_np(X)
    ctx.save_npy("logits_all.npy", logits)
    save_head(ctx, "head", head)
    cl = clusters_of(vd, dv)
    rep = _dev_report(logits[dv], y[dv], cl, cfg.n_boot, ctx.seed)
    ncm = nearest_class_mean_logits(X[tr], y[tr], X[dv], C)
    probe = fit_linear_probe(X[tr], y[tr], C, l2=1e-1)
    base = {"nearest_class_mean": _dev_report(ncm, y[dv], cl, cfg.n_boot, ctx.seed)["accuracy"],
            "linear_probe": _dev_report(probe.logits(X[dv]), y[dv], cl, cfg.n_boot, ctx.seed)["accuracy"]}
    metrics = {"dev": rep, "dev_baselines_accuracy": base, "train_steps": res.step, "best_val": res.best_metric, "feature": cfg.feature,
               "n_dev_clusters": len(set(cl)), "n_train_rows": int(len(tr))}
    return StageOutcome(StageStatus.DONE, metrics, [], [f"scope={ctx.scope}: per-view semantic head trained; DEV numbers only, no TEST access"],
                        {"seeded_reproducible": True})


# ------------------------------------------------------------------------------------------------------------------ S2
def _perceive_chunked(pipe: ObjectPipeline, vd, chunk: int = 4096) -> Dict[str, np.ndarray]:
    n = len(vd)
    app = np.zeros((n, vd.dim), np.float32)
    box = np.zeros((n, 4), np.float32)
    cen = np.zeros((n, 2), np.float32)
    vis = np.zeros(n, np.float32)
    occluded = np.zeros(n, bool)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        sts = pipe.perceive(vd.patches[a:b], [f"obj-{s}" for s in vd.seq_ids[a:b]], vd.cameras[a:b], [int(f) for f in vd.frame_ids[a:b]],
                            None if vd.quality is None else vd.quality[a:b])
        for k, s in enumerate(sts):
            app[a + k], box[a + k], cen[a + k], vis[a + k], occluded[a + k] = s.appearance, s.box_xyxy, s.centroid_xy, s.visibility, s.status != "ACTIVE"
    return {"appearance": app, "box": box, "centroid": cen, "visibility": vis, "occluded": occluded}


def run_s2(ctx: StageContext) -> StageOutcome:
    from ..core.errors import StageBlocked
    cfg: ObjectsConfig = ctx.cfg                        # type: ignore[assignment]
    vd, parts = load_data(ctx)
    if vd.patches is None:
        raise StageBlocked("S2 needs patch tokens (pooled grid) in the feature store; extract with grid > 0")
    ix = role_indices(vd, parts)
    tr, dv = ix[SplitRole.TRAIN], ix[SplitRole.DEV]
    y, C, P = vd.labels, vd.classes.n, vd.patches
    notes: List[str] = []
    mh = None
    mask_metrics: Dict[str, Any] = {}
    if cfg.use_mask_supervision and vd.mask is not None:
        tc = train_config("S2-mask", ctx.seed, cfg.mask_train, **{**_SMOKE_TRAIN, "max_steps": 250, "lr": 3e-3})
        mh, res = train_mask_head(P[tr], vd.mask[tr], P[dv], vd.mask[dv], vd.side, tc, ctx.dir / "ckpt_mask", cfg.mask_hidden,
                                  session=ctx.session, store=ctx.store)
        if res.status != "DONE":
            return StageOutcome(StageStatus.PAUSED, {"stage": "mask_head", "step": res.step}, [f"paused: {res.stop_reason}"])
        provider = PredictedMaskProvider(mh)
        mask_source = "PREDICTED"
        torch.save({k: v.cpu() for k, v in mh.state_dict().items()}, ctx.dir / "mask_head.pt")
        with torch.no_grad():
            mp = torch.sigmoid(mh.eval()(torch.from_numpy(P[dv].astype(np.float32))))
            iou = mask_iou((mp > 0.5).float(), torch.from_numpy(vd.mask[dv].reshape(len(dv), -1).astype(np.float32))).numpy()
        mask_metrics = {"dev_mask_iou": cluster_bootstrap_ci(iou, clusters_of(vd, dv), n_boot=cfg.n_boot, seed=ctx.seed).to_dict(),
                        "note": "ground-truth masks were TARGETS during fitting and are the evaluation reference here; never inference inputs"}
    else:
        provider, mask_source = FullImageMaskProvider(), "NONE"
        notes.append("no mask supervision: full-image pooling (equals global mean pooling); W1's object-centric claim is NOT exercised")
    pipe = ObjectPipeline(provider, vd.side)
    arr = _perceive_chunked(pipe, vd)
    ctx.save_npy("object_features.npy", arr["appearance"])
    ctx.save_npy("visibility.npy", arr["visibility"])
    ood_dir = ctx.upstream_dir("S0") / "ood_viewdata"
    if ood_dir.exists():                                   # held-out categories: the SAME mask head + pooling, for the S3 novel-category evaluation only
        vd_ood = ViewData.load(ood_dir)
        if vd_ood.patches is not None:
            arr_o = _perceive_chunked(pipe, vd_ood)
            ctx.save_npy("ood_object_features.npy", arr_o["appearance"])
            ctx.save_npy("ood_visibility.npy", arr_o["visibility"])
    ctx.save_npy("boxes.npy", arr["box"])
    ctx.save_npy("centroids.npy", arr["centroid"])
    ctx.write_json("objects.json", {"mask_source": mask_source, "n_rows": len(vd), "side": vd.side, "occluded_fraction": float(arr["occluded"].mean()),
                                    "visibility_proxy": "relative predicted-mask area vs the running max for that object (UNVALIDATED proxy)"})
    # representation comparison (the compare-before-you-commit harness); the oracle arm exists only if GT masks exist
    comp = compare_representations(vd, tr, dv, mh, n_boot=cfg.n_boot, seed=ctx.seed)
    # object head on predicted-mask-pooled features
    X = arr["appearance"]
    hc = HeadConfig(in_dim=X.shape[1], n_classes=C, kind=cfg.head_kind)
    tc = train_config("S2-head", ctx.seed, cfg.head_train, **_SMOKE_TRAIN)
    head, res = train_semantic_head(X[tr], y[tr], X[dv], y[dv], hc, tc, ctx.dir / "ckpt_head", session=ctx.session, store=ctx.store)
    if res.status != "DONE":
        return StageOutcome(StageStatus.PAUSED, {"stage": "object_head", "step": res.step}, [f"paused: {res.stop_reason}"])
    logits = head.logits_np(X)
    ctx.save_npy("logits_obj.npy", logits)
    save_head(ctx, "head_obj", head)
    cl = clusters_of(vd, dv)
    metrics: Dict[str, Any] = {"dev_object_head": _dev_report(logits[dv], y[dv], cl, cfg.n_boot, ctx.seed), "representation_comparison_dev": comp,
                               "mask": mask_metrics, "mask_source": mask_source, "n_dev_clusters": len(set(cl))}
    if cfg.train_encoder:
        metrics["object_encoder"] = _train_encoder(ctx, cfg, vd, arr["appearance"], tr, dv, notes)
        if metrics["object_encoder"].get("status") == "PAUSED":
            return StageOutcome(StageStatus.PAUSED, metrics, notes)
    mp = comp.get("mask_predicted")
    if mp is not None:                                       # the two G2 criteria, measured on DEV (paired, sequence-cluster bootstrap)
        g2 = {"acc_gain_object_vs_cls": mp["acc_diff_vs_global_cls"]}
        if "acc_gap_to_oracle" in mp:
            g2["acc_gap_predicted_vs_oracle_masks"] = mp["acc_gap_to_oracle"]
        metrics["gates"] = {"G2": g2}
    claims = [f"scope={ctx.scope}: object-centric features built from {mask_source} masks; DEV comparison only"]
    inv = {"gt_masks_absent_from_production": mask_source != "GROUND_TRUTH_ORACLE", "typed_object_state_complete": True,
           "oracle_never_in_ledger": oracle_refusal_control(vd.classes)}
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, inv)


def oracle_refusal_control(classes) -> bool:
    """EXECUTED negative control: the production evidence ledger accepts a record built from predicted masks and refuses one built from ground-truth oracle masks
    (same factory, same code path as inference).  It checks the mechanism, not the data: it stays True as long as the refusal works."""
    from ..api.records import RecordFactory
    from ..core.errors import LeakageError
    from ..core.provenance import MaskSource
    from ..ledger import EvidenceLedger

    def rec(ms):
        return RecordFactory(classes, "control-model", "control-encoder", None, None, ms, "control", "synthetic_id").make(np.zeros(len(classes.names)), "ctrl-seq", 0, "ctrl-img")

    led = EvidenceLedger(ledger_id="oracle-control")
    led.append_evidence(rec(MaskSource.PREDICTED))
    try:
        led.append_evidence(rec(MaskSource.GROUND_TRUTH_ORACLE))
    except LeakageError:
        return True
    return False


def _train_encoder(ctx: StageContext, cfg: ObjectsConfig, vd, app: np.ndarray, tr: np.ndarray, dv: np.ndarray, notes: List[str]) -> Dict[str, Any]:
    """Optional pose-aware multi-view encoder: positives are two views of one sequence (no class labels are used)."""
    rng = np.random.default_rng(derive_seed("s2-encoder-pairs", ctx.seed))

    def pairs(rows: np.ndarray, per_seq: int):
        seqs = sorted({vd.seq_ids[i] for i in rows})
        rs = set(rows.tolist())
        a, b = [], []
        for s in seqs:
            idx = [i for i in vd.seq_index[s] if i in rs]
            if len(idx) < 2:
                continue
            for _ in range(per_seq):
                i, j = rng.choice(len(idx), 2, replace=False)
                a.append(idx[i]); b.append(idx[j])
        return np.array(a), np.array(b)

    pose = lambda idx: np.stack([camera_pose_features(vd.cameras[i]) if vd.cameras[i] is not None else np.zeros(7, np.float32) for i in idx])
    ia, ib = pairs(tr, 6)
    va, vb = pairs(dv, 1)
    ec = ObjectEncoderConfig(in_dim=app.shape[1], id_dim=cfg.encoder_dim, hidden=128)
    tc = train_config("S2-encoder", ctx.seed, cfg.encoder_train, **{**_SMOKE_TRAIN, "batch_size": 32, "max_steps": 150})
    enc, res = train_object_encoder(app[ia], app[ib], pose(ia), pose(ib), (app[va], app[vb]), ec, tc, ctx.dir / "ckpt_encoder", session=ctx.session,
                                    store=ctx.store)
    if res.status != "DONE":
        return {"status": "PAUSED", "step": res.step}
    torch.save({k: v.cpu() for k, v in enc.state_dict().items()}, ctx.dir / "object_encoder.pt")
    ctx.write_json("object_encoder_config.json", ec.to_dict())
    ctx.save_npy("id_codes.npy", enc.embed(app))
    notes.append("object encoder trained and saved; its codes are an artifact (id_codes.npy) and are NOT wired into the head or world model by default; "
                 "InfoNCE batches can contain several pairs of one object (documented false negatives)")
    return {"status": "DONE", "dev_view_retrieval_top1": res.last_metrics.get("val_top1"), "n_train_pairs": int(len(ia)), "n_dev_pairs": int(len(va))}
