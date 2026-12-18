"""The three heavy trainers behind the Kaggle S5/S6 configuration (mask head, object encoder, world model) under ``ddp="spawn"``: 2 gloo workers on CPU.

What this pins, per trainer: the run finishes on 2 processes and says so (``world == 2``), the returned model lives on the CPU, its quality is in the range
of the single-process run on the same data (a regression guard, not a scientific gate), and a paused-then-resumed spawned run ends with the weights of an
uninterrupted spawned run.  NCCL on real T4s is *not* covered here (blocker B-002).

The spawned workers re-import ``__main__``; pytest is the entry point here, so nothing needs a guard.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rhan.core.provenance import SplitRole
from rhan.datasets import make_multiview_dataset, stratified_partition
from rhan.datasets.splits import indices_for
from rhan.objects import ObjectEncoderConfig, camera_pose_features, train_mask_head, train_object_encoder
from rhan.simulator import ControlledViewWorld, collect_action_dataset
from rhan.training import SessionManager, TrainConfig
from rhan.world_model import PredictorConfig, make_windows, train_world_model
from rhan.world_model.predictor import WorldModel, world_loss


def _tc(stage, ddp, steps=60, **kw):
    base = dict(stage_id=stage, max_steps=steps, batch_size=32, lr=3e-3, warmup_steps=5, eval_every_steps=20, checkpoint_every_steps=10, log_every_steps=10,
                amp=False, ddp=ddp, ddp_procs=2, seed=3)
    base.update(kw)
    return TrainConfig(**base)


def _same_weights(a, b, atol=1e-6):
    for (n, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.allclose(x, y, atol=atol), n


def _pause_resume_equals_uninterrupted(tmp_path, run, steps=60):
    """``run(tag, session) -> (model, TrainResult)``.  Same world size both times: the spawned reference vs. a spawned run cut at its first step boundary."""
    ref, rres = run("ref", None)
    _, r1 = run("cut", SessionManager(max_seconds=0.0, safety_margin_s=0.0))
    assert rres.status == "DONE" and rres.step == steps
    assert r1.status == "PAUSED" and r1.step < steps and r1.world == 2
    cut, r2 = run("cut", None)
    assert r2.status == "DONE" and r2.step == steps and r2.world == 2
    _same_weights(ref, cut)


# ---------------------------------------------------------------------------------------------------------------------- mask head
@pytest.fixture(scope="module")
def mv():
    d = make_multiview_dataset(n_classes=4, seqs_per_class=10, frames=6, dim=24, side=8, seed=11)
    parts = stratified_partition({s: str(d.labels[i[0]]) for s, i in d.seq_index.items()})
    tr, va = (indices_for(d.seq_ids, parts, r) for r in (SplitRole.TRAIN, SplitRole.DEV))
    return d, tr, va


def _mask(mv, tmp_path, tag, ddp, session=None):
    d, tr, va = mv
    return train_mask_head(d.patches[tr], d.mask[tr], d.patches[va], d.mask[va], d.side, _tc("mh", ddp), tmp_path / tag, session=session)


def test_mask_head_trains_on_two_processes_with_single_process_quality(mv, tmp_path):
    one_m, one = _mask(mv, tmp_path, "one", "off")
    two_m, two = _mask(mv, tmp_path, "two", "spawn")
    assert one.status == two.status == "DONE" and one.world == 1 and two.world == 2
    assert next(two_m.parameters()).device.type == "cpu"
    iou1, iou2 = one.last_metrics["eval_val_iou"], two.last_metrics["eval_val_iou"]
    assert iou2 > 0.5 and iou2 > iou1 - 0.1, (iou1, iou2)


def test_mask_head_spawn_pause_and_resume_equals_an_uninterrupted_run(mv, tmp_path):
    _pause_resume_equals_uninterrupted(tmp_path, lambda tag, s: _mask(mv, tmp_path, tag, "spawn", s))


# ---------------------------------------------------------------------------------------------------------------------- object encoder
def _pairs(d, rows):
    seqs = np.array(d.seq_ids)
    xa, xb, pa, pb = [], [], [], []
    for s in sorted(set(seqs[rows])):
        ii = np.where(seqs == s)[0]
        xa.append(d.cls[ii[0]]); xb.append(d.cls[ii[-1]])
        pa.append(camera_pose_features(d.cameras[ii[0]])); pb.append(camera_pose_features(d.cameras[ii[-1]]))
    return np.array(xa), np.array(xb), np.array(pa), np.array(pb)


def _encoder(mv, tmp_path, tag, ddp, session=None):
    d, tr, va = mv
    xa, xb, pa, pb = _pairs(d, tr)
    va_a, va_b, _, _ = _pairs(d, va)
    cfg = ObjectEncoderConfig(in_dim=24, id_dim=16, view_dim=8, hidden=64)
    # 20 training objects: a per-device batch of 8 on 2 processes is a global batch of 16 (a larger one cannot be filled and is refused)
    return train_object_encoder(xa, xb, pa, pb, (va_a, va_b), cfg, _tc("enc", ddp, batch_size=8, best_metric="val_loss"), tmp_path / tag, session=session)


def test_object_encoder_trains_on_two_processes_with_two_forward_passes_per_step(mv, tmp_path):
    """The loss calls the DDP-wrapped encoder once per view (two forwards, one backward); gradients must still be synchronised without error."""
    one_m, one = _encoder(mv, tmp_path, "one", "off")
    two_m, two = _encoder(mv, tmp_path, "two", "spawn")
    assert one.status == two.status == "DONE" and two.world == 2 and next(two_m.parameters()).device.type == "cpu"
    # 8 validation objects: chance is 1/8.  Both runs must be far above it; the guard is deliberately loose (the validation set is tiny).
    assert one.last_metrics["eval_val_top1"] >= 0.5 and two.last_metrics["eval_val_top1"] >= 0.5, (one.last_metrics, two.last_metrics)
    assert two.last_metrics["eval_val_loss"] < 1.5 * one.last_metrics["eval_val_loss"] + 0.1


def test_object_encoder_spawn_pause_and_resume_equals_an_uninterrupted_run(mv, tmp_path):
    _pause_resume_equals_uninterrupted(tmp_path, lambda tag, s: _encoder(mv, tmp_path, tag, "spawn", s))


def test_a_dataset_too_small_for_the_global_batch_is_refused_with_the_reason(mv, tmp_path):
    from rhan.training.spawn import SpawnError
    d, tr, va = mv
    xa, xb, pa, pb = _pairs(d, tr)
    va_a, va_b, _, _ = _pairs(d, va)
    cfg = ObjectEncoderConfig(in_dim=24, id_dim=16, view_dim=8, hidden=64)
    with pytest.raises(SpawnError, match="cannot fill a global batch of 32"):                 # 20 objects, 16 per device on 2 devices
        train_object_encoder(xa, xb, pa, pb, (va_a, va_b), cfg, _tc("enc", "spawn", batch_size=16), tmp_path / "big")


# ---------------------------------------------------------------------------------------------------------------------- world model
@pytest.fixture(scope="module")
def action_data():
    w = ControlledViewWorld(world_seed=1)
    dat = collect_action_dataset(w, 80, 12, "random", seed=1)
    eps = np.array([int(s[2:]) for s in dat["seq_ids"]])
    rows = lambda lo, hi: np.where((eps >= lo) & (eps < hi))[0]               # noqa: E731

    def mk(r):
        return make_windows(dat["features"], dat["poses"], dat["visibility"], dat["seq_ids"], dat["frame_ids"], r, history=4, max_ahead=1, seed=2,
                            actions=dat["actions"])
    return mk(rows(0, 60)), mk(rows(60, 80)), int(np.asarray(dat["actions"]).shape[-1]), int(np.asarray(dat["features"]).shape[-1])


def _world(action_data, tmp_path, tag, ddp, kind, action, session=None):
    wtr, wva, adim, fdim = action_data
    cfg = PredictorConfig(feat_dim=fdim, d_model=48, d_latent=12, kind=kind, action_dim=adim if action else 0)
    return train_world_model(wtr, wva, cfg, _tc("wm", ddp, batch_size=64, lr=1e-3), tmp_path / tag, session=session)


@pytest.mark.parametrize("kind,action", [("transformer", False), ("gru", False), ("transformer", True)])
def test_world_model_trains_on_two_processes_with_single_process_quality(action_data, tmp_path, kind, action):
    """Passive transformer, passive GRU and the action-conditioned model: the member trainers the S5 / S6 configurations spawn."""
    one_m, one = _world(action_data, tmp_path, "one", "off", kind, action)
    two_m, two = _world(action_data, tmp_path, "two", "spawn", kind, action)
    assert one.status == two.status == "DONE" and one.world == 1 and two.world == 2 and next(two_m.parameters()).device.type == "cpu"
    assert two_m.cfg.mode == ("action" if action else "passive")
    v1, v2 = one.last_metrics["eval_val_loss"], two.last_metrics["eval_val_loss"]
    assert np.isfinite(v2) and abs(v2 - v1) < 0.15 * abs(v1) + 0.05, (v1, v2)


@pytest.mark.parametrize("kind,action", [("transformer", False), ("gru", False), ("transformer", True)])
def test_world_model_spawn_pause_and_resume_equals_an_uninterrupted_run(action_data, tmp_path, kind, action):
    _pause_resume_equals_uninterrupted(tmp_path, lambda tag, s: _world(action_data, tmp_path, tag, "spawn", kind, action, s))


def test_the_unused_latent_readout_takes_part_in_the_loss_with_zero_weight(action_data):
    """``WorldModel.z`` has no training target.  DDP needs every parameter-dependent forward output to reach the loss, so ``world_loss`` adds ``0 * z.sum()``:
    the loss value is the NLL + vis term exactly, and ``z`` gets an explicit zero gradient (not ``None``)."""
    wtr, _, adim, fdim = action_data
    torch.manual_seed(0)
    m = WorldModel(PredictorConfig(feat_dim=fdim, d_model=32, d_latent=8, kind="transformer"))
    d = {k: torch.from_numpy(np.asarray(v)) for k, v in wtr.batch_dict().items()}
    m.norm.fit(d["last_x"], d["tx"])
    b = {k: v[:64] for k, v in d.items()}
    loss, met = world_loss(m, b, vis_weight=0.1)
    loss.backward()
    assert loss.item() == pytest.approx(met["nll"] + 0.1 * met["vis"], rel=1e-5, abs=1e-6)
    for n, p in m.named_parameters():
        assert p.grad is not None, f"{n} received no gradient: DDP would hang or raise"
    assert float(m.z.weight.grad.abs().sum()) == 0.0 and float(m.z.bias.grad.abs().sum()) == 0.0
    assert float(m.mu.weight.grad.abs().sum()) > 0.0                                      # the trained heads do learn


def test_world_loss_reads_the_normaliser_through_a_ddp_style_wrapper(action_data):
    """The DDP wrapper hides the model's own attributes (``norm``); ``world_loss`` must still find them and call the model *through* the wrapper."""
    wtr, _, adim, fdim = action_data
    m = WorldModel(PredictorConfig(feat_dim=fdim, d_model=32, d_latent=8, kind="gru"))
    d = {k: torch.from_numpy(np.asarray(v)) for k, v in wtr.batch_dict().items()}
    m.norm.fit(d["last_x"], d["tx"])
    b = {k: v[:32] for k, v in d.items()}

    class Wrapper(torch.nn.Module):                                                       # exposes only ``forward`` and ``module``, like DDP
        def __init__(self, inner):
            super().__init__()
            self.module = inner
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return self.module(x)

    w = Wrapper(m)
    assert not hasattr(w, "norm")
    l1, _ = world_loss(w, b)
    l0, _ = world_loss(m, b)
    assert w.calls == 1 and float(l1.detach()) == pytest.approx(float(l0.detach()))
