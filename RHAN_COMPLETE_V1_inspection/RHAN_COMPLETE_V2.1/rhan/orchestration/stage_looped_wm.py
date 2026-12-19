"""S12 extension stage: looped world model with per-sample multi-exit reporting (no gate thresholds).

Inputs follow S5 exactly (features, poses, sequence splits) and windows are built with the same leakage report.
This is an extension stage (not in run_all); Claude wires ``LoopedWMConfig`` and ``run_s12`` into the registry.
All numbers are reported only, on simulated/synthetic smoke fixtures in tests; real weights/data are not used here.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List

import numpy as np
import torch

from ..core.errors import StageBlocked
from ..core.provenance import SplitRole
from ..evaluation.stats import paired_cluster_bootstrap_diff
from ..world_model import (LoopedPredictor, LoopedPredictorConfig, ModelSet, Persistence, make_windows,
                           train_looped_predictor)
from ..world_model.data import Windows
from ..world_model.looped import looped_world_loss
from ..world_model.training import gaussian_nll
from .cfg_looped_wm import LoopedWMConfig
from .common import ci_dict, load_data, role_indices, split_halves
from .configs import train_config
from .context import StageContext, StageOutcome, StageStatus
from .stage_perception import _SMOKE_TRAIN
from .stage_world import leakage_report, pose_array, world_inputs

_LOOPED_TRAIN = {**_SMOKE_TRAIN, "max_steps": 400, "lr": 2e-3, "eval_every_steps": 100, "checkpoint_every_steps": 100}


def _param_count(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _gradient_flows_all_exits(model: LoopedPredictor, w: Windows, vis_weight: float) -> bool:
    """Every exit's own loss must backprop non-zero gradient into the shared block and head."""
    b = {k: torch.from_numpy(np.asarray(v[: min(8, len(w))])) for k, v in w.batch_dict().items()}
    model.train()
    target_r = (b["tx"] - b["last_x"]) / model.norm.r_sd
    for j in range(int(model.cfg.n_loops)):
        model.zero_grad(set_to_none=True)
        out = model(b)
        e = out["exits"][j]
        nll = 0.5 * (e["logvar"] + (target_r - e["r_mu"]) ** 2 * torch.exp(-e["logvar"])).mean()
        vis = torch.nn.functional.binary_cross_entropy_with_logits(e["vis_logit"], b["tvis"].clamp(0, 1))
        loss = nll + vis_weight * vis
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not any(float(g.abs().sum()) > 0.0 for g in grads):
            return False
    model.eval()
    return True


def run_s12(ctx: StageContext) -> StageOutcome:
    cfg: LoopedWMConfig = ctx.cfg                                    # type: ignore[assignment]
    vd, parts = load_data(ctx)
    ix = role_indices(vd, parts)
    tr, dv, cb = ix[SplitRole.TRAIN], ix[SplitRole.DEV], ix[SplitRole.CALIB]
    feats, vis = world_inputs(ctx, vd, cfg.feature_from)
    poses, n_missing = pose_array(vd)
    if n_missing == len(vd):
        raise StageBlocked("S12 needs camera poses")
    a_rows, b_rows = split_halves(vd, dv, "s12-dev")
    for name, rows in (("DEV-A", a_rows), ("DEV-B", b_rows), ("CALIB", cb)):
        if len({vd.seq_ids[i] for i in rows}) < 2:
            raise StageBlocked(f"S12 needs at least 2 sequences in {name}")
    D = feats.shape[1]

    def mk(rows, **kw) -> Windows:
        return make_windows(feats, poses, vis, vd.seq_ids, vd.frame_ids, rows, history=cfg.history,
                            max_ahead=cfg.max_ahead, seed=ctx.seed, **kw)

    W = {"train": mk(tr, drop_prob=cfg.train_drop_prob), "val": mk(a_rows), "calib": mk(cb),
         "eval": mk(b_rows), "eval_drop": mk(b_rows, drop_prob=cfg.eval_drop_prob)}
    seqs_of = lambda rows: sorted({vd.seq_ids[i] for i in rows})
    leak = leakage_report(W, {"train": seqs_of(tr), "val": seqs_of(a_rows), "calib": seqs_of(cb),
                              "eval": seqs_of(b_rows), "eval_drop": seqs_of(b_rows)})

    pbase = dict(feat_dim=D, d_model=cfg.d_model, d_latent=cfg.d_latent, n_loops=cfg.n_loops,
                 weight_scheme=cfg.weight_scheme, exit_policy=cfg.exit_policy, exit_depth=cfg.exit_depth,
                 exit_threshold=cfg.exit_threshold)
    pcfg = LoopedPredictorConfig(**pbase)
    members = []
    for i in range(cfg.n_members):
        tc = train_config(f"{ctx.stage_id}-m{i}", ctx.seed + 7919 * i, cfg.train, **_LOOPED_TRAIN)
        m, res = train_looped_predictor(W["train"], W["val"], pcfg, tc, ctx.dir / f"ckpt_m{i}",
                                        vis_weight=cfg.vis_weight, session=ctx.session, store=ctx.store)
        if res.status != "DONE":
            return StageOutcome(StageStatus.PAUSED, {"member": i, "step": res.step}, [f"paused: {res.stop_reason}"])
        members.append(m)
    ms = ModelSet(members)
    ms.save(ctx.dir / "world")
    model = members[0]

    # ---- per-exit evaluation on DEV-B
    ev = W["eval"]
    b = {k: torch.from_numpy(np.asarray(v)) for k, v in ev.batch_dict().items() if k not in ("tx", "tvis")}
    with torch.no_grad():
        out = model(b)
    tvis = torch.from_numpy(np.asarray(ev.tvis))
    metrics: Dict[str, Any] = {"n_loops": int(cfg.n_loops), "param_count": _param_count(model),
                               "exit_policy": cfg.exit_policy, "weight_scheme": cfg.weight_scheme}
    for j, e in enumerate(out["exits"]):
        mean_j = b["last_x"] + e["r_mu"] * model.norm.r_sd
        std_j = torch.exp(0.5 * e["logvar"]) * model.norm.r_sd
        metrics[f"exit_{j}_nll"] = float(gaussian_nll(mean_j.numpy(), std_j.numpy(), ev.tx).mean())
        metrics[f"exit_{j}_mse"] = float(((mean_j.numpy() - ev.tx) ** 2).mean())
        metrics[f"exit_{j}_vis"] = float(torch.nn.functional.binary_cross_entropy_with_logits(e["vis_logit"], tvis).detach())
    sel = out["exit_index"].detach().cpu().numpy().astype(int)
    metrics["selected_exit_distribution"] = {str(j): int((sel == j).sum()) for j in range(int(cfg.n_loops))}

    oe = ms.predict(ev)
    pers = Persistence().fit(W["train"])
    pm, ps = pers.predict(ev)
    nll_pers, nll_model = gaussian_nll(pm, ps, ev.tx), gaussian_nll(oe["mean"], oe["std"], ev.tx)
    diff = paired_cluster_bootstrap_diff(nll_pers, nll_model, ev.seq, n_boot=cfg.n_boot, seed=ctx.seed)
    metrics["skill_vs_persistence_nll"] = ci_dict(diff)

    p1 = LoopedPredictorConfig(**{**pbase, "n_loops": 1})
    tying_ok = _param_count(LoopedPredictor(p1)) == _param_count(model)
    grad_ok = _gradient_flows_all_exits(model, W["train"], cfg.vis_weight)
    invariants = {"no_future_leakage": bool(leak["ok"]), "weight_tying_param_count_independent_of_T": bool(tying_ok),
                  "gradient_flows_to_all_exits": bool(grad_ok)}
    ctx.write_json("looped_report.json", {"metrics": metrics, "windows": leak, "per_exit": True,
                                          "note": "REPORTED numbers only; no gate thresholds; smoke/development scope"})
    claims = [f"scope={ctx.scope}: looped predictor (n_loops={cfg.n_loops}, {metrics['param_count']} parameters) "
              f"selected-exit NLL skill vs persistence {metrics['skill_vs_persistence_nll']['estimate']:+.4f} "
              f"[{metrics['skill_vs_persistence_nll']['lo']:+.4f}, {metrics['skill_vs_persistence_nll']['hi']:+.4f}] on DEV-B; "
              "a measurement, not a gate decision"]
    notes = ["looped multi-exit is an extension experiment; no claim that looping or early exit improves performance"]
    return StageOutcome(StageStatus.DONE, metrics, notes, claims, invariants)
