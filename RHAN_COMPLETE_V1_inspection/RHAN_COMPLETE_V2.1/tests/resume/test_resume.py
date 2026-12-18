"""Cross-session resume: a paused+resumed run must equal an uninterrupted run bit-for-bit."""
import os
import socket

import pytest
import torch
from torch import nn

from rhan.core.errors import IntegrityError, ResumeError
from rhan.storage import LocalStore
from rhan.training import (CheckpointManager, ResumableBatchSampler, SessionManager, StageTrainer, TensorDictDataset,
                           TrainConfig)


def make(seed=0, n=96, d=8):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).long()
    return TensorDictDataset(x=x, y=y)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.f = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 2))

    def forward(self, x):
        return self.f(x)


def loss_fn(model, b):
    out = model(b["x"])
    loss = nn.functional.cross_entropy(out, b["y"])
    return loss, {"acc": (out.argmax(1) == b["y"]).float().mean().item()}


def eval_fn_factory(ds):
    def ev(model):
        with torch.no_grad():
            out = model(ds.t["x"])
            return {"val_loss": float(nn.functional.cross_entropy(out, ds.t["y"]))}
    return ev


def cfg(**kw):
    base = dict(stage_id="toy", seed=5, max_steps=30, batch_size=16, grad_accum=2, lr=1e-2, warmup_steps=3,
                eval_every_steps=5, checkpoint_every_steps=4, log_every_steps=5, amp=False, ddp="off")
    base.update(kw)
    return TrainConfig(**base)


def run(tmp, c, session=None, ds=None):
    ds = ds or make()
    tr = StageTrainer(Net(), ds, loss_fn, c, tmp, eval_fn=eval_fn_factory(make(1)), data_hash=ds.content_hash(),
                      session=session)
    return tr, tr.fit()


def test_sampler_positions_are_deterministic_and_resumable():
    a = ResumableBatchSampler(50, 8, seed=1)
    it = iter(a)
    for _ in range(9):
        next(it)
    st = a.state_dict()
    rest = [next(it) for _ in range(5)]
    b = ResumableBatchSampler(50, 8, seed=1)
    b.load_state_dict(st)
    it2 = iter(b)
    assert [next(it2) for _ in range(5)] == rest
    with pytest.raises(ValueError):
        ResumableBatchSampler(50, 8, seed=2).load_state_dict(st)


def test_ranks_partition_global_batch():
    s0, s1 = ResumableBatchSampler(64, 4, 3, 0, 2), ResumableBatchSampler(64, 4, 3, 1, 2)
    b0, b1 = next(iter(s0)), next(iter(s1))
    assert set(b0).isdisjoint(b1) and len(b0) == len(b1) == 4


def test_pause_and_resume_equals_uninterrupted(tmp_path):
    trA, resA = run(tmp_path / "A", cfg())
    assert resA.status == "DONE" and resA.step == 30
    # interrupted run: stop request after a few polls
    polls = {"n": 0}

    class Flaky(SessionManager):
        def should_stop(self):
            polls["n"] += 1
            return polls["n"] == 11            # pause at step 11 (not on a checkpoint boundary on purpose)
    trB1, resB1 = run(tmp_path / "B", cfg(), session=Flaky())
    assert resB1.status == "PAUSED" and resB1.step == 11 and resB1.exit_code == 75
    trB2, resB2 = run(tmp_path / "B", cfg())                       # fresh process: resumes automatically
    assert resB2.status == "DONE" and resB2.step == 30
    sa, sb = trA.model.state_dict(), trB2.model.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k                        # bitwise identical (incl. dropout RNG stream)
    assert trA.best == trB2.best
    assert (tmp_path / "A" / "train_log.jsonl").exists() and (tmp_path / "B" / "train_log.jsonl").exists()


class Crash(BaseException):
    """What a SIGKILL looks like from the inside: nothing after it runs, nothing is flushed, no checkpoint is written."""


def test_a_crash_between_checkpoints_replays_the_lost_steps_identically(tmp_path):
    trA, _ = run(tmp_path / "A", cfg())
    polls = {"n": 0}

    class Dies(SessionManager):
        def should_stop(self):
            polls["n"] += 1
            if polls["n"] == 11:                         # after step 11; the last periodic checkpoint is at step 8 (every 4 steps)
                raise Crash()
            return False
    with pytest.raises(Crash):
        run(tmp_path / "B", cfg(), session=Dies())
    saved = CheckpointManager(tmp_path / "B").load_latest()
    assert saved["step"] == 8, "steps 9-11 existed only in memory"
    trB, resB = run(tmp_path / "B", cfg())
    assert resB.status == "DONE" and resB.step == 30
    sa, sb = trA.model.state_dict(), trB.model.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa), "the replayed steps must reproduce the uninterrupted run bit for bit (data order, dropout stream, optimizer)"
    assert trA.best == trB.best


def test_leftovers_of_a_crash_during_a_checkpoint_write_are_ignored(tmp_path):
    run(tmp_path / "T", cfg(max_steps=12))
    ck = tmp_path / "T" / "ckpt"
    step = CheckpointManager(tmp_path / "T").load_latest()["step"]
    assert step == 12
    (ck / ".rolling_000000099.pt.tmp4242").write_bytes(b"half a checkpoint")                 # died while writing the temporary file
    (ck / ".LATEST.json.tmp4242").write_bytes(b"{")
    newest = sorted(ck.glob("rolling_*.pt"))[-1]
    (ck / "rolling_000000099.pt").write_bytes(newest.read_bytes())                             # renamed into place, but died before its .sha256 sidecar was written
    assert CheckpointManager(tmp_path / "T").load_latest()["step"] == step, "an unverified file is never trusted, however new its name"
    _tr, res = run(tmp_path / "T", cfg(max_steps=12))
    assert res.status == "DONE" and res.step == 12


def test_resume_refuses_different_experiment(tmp_path):
    run(tmp_path / "R", cfg(max_steps=8))
    with pytest.raises(ResumeError):
        run(tmp_path / "R", cfg(max_steps=8, lr=0.5))             # different config hash... (lr is identity)
    with pytest.raises(ResumeError):
        run(tmp_path / "R", cfg(max_steps=8), ds=make(seed=99))   # different data hash


def test_corrupt_latest_falls_back_to_previous(tmp_path):
    tr, _ = run(tmp_path / "C", cfg(max_steps=12))
    mgr = CheckpointManager(tmp_path / "C")
    files = mgr.rolling_files()
    assert len(files) >= 2
    files[-1].write_bytes(b"corrupted bytes")
    st = mgr.load_latest()
    assert st is not None and st["step"] < 12
    for f in files:
        f.write_bytes(b"x")
    with pytest.raises(IntegrityError):
        mgr.load_latest()


def test_rolling_keep_and_best_checkpoint(tmp_path):
    tr, res = run(tmp_path / "K", cfg(keep_rolling=2))
    mgr = CheckpointManager(tmp_path / "K", 2)
    assert len(mgr.rolling_files()) == 2
    best = mgr.best_info()
    assert best is not None and best["metric"] == pytest.approx(tr.best)
    assert mgr.load_best()["step"] == best["step"]


def test_checkpoint_roundtrip_through_store(tmp_path):
    store = LocalStore(tmp_path / "store")
    ds = make()
    tr = StageTrainer(Net(), ds, loss_fn, cfg(max_steps=8), tmp_path / "S", data_hash=ds.content_hash(), store=store,
                      store_prefix="stage/toy")
    tr.fit()
    keys = store.list("stage/toy")
    assert any(k.endswith("LATEST.json") for k in keys) and any(k.endswith(".pt") for k in keys)
    fresh = CheckpointManager(tmp_path / "S2")
    assert fresh.download_all(store, "stage/toy") == len(keys)
    assert fresh.load_latest()["step"] == 8


def test_session_budget_pauses_gracefully(tmp_path):
    t = {"now": 0.0}
    sess = SessionManager(max_seconds=100, safety_margin_s=10, clock=lambda: t["now"])
    assert not sess.should_stop()
    t["now"] = 91
    assert sess.should_stop() and "budget" in sess.reason


def test_nonfinite_loss_stops(tmp_path):
    def bad(model, b):
        return model(b["x"]).sum() * float("nan"), {}
    ds = make()
    tr = StageTrainer(Net(), ds, bad, cfg(max_steps=3), tmp_path / "N", data_hash=ds.content_hash())
    with pytest.raises(FloatingPointError):
        tr.fit()


# ----------------------------------------------------------------------------------------- DDP on CPU (gloo)
def _free_port():
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _ddp_worker(rank, world, port, out):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    ds = make()
    tr = StageTrainer(Net(), ds, loss_fn, cfg(max_steps=10, grad_accum=1, ddp="auto", device="cpu"), os.path.join(out, "ddp"),
                      eval_fn=eval_fn_factory(make(1)), data_hash=ds.content_hash())
    tr.fit()
    if rank == 0:
        torch.save({k: v for k, v in tr._unwrapped().state_dict().items()}, os.path.join(out, "ddp_final.pt"))
    from rhan.training import gpu
    gpu.cleanup(tr.dist)


@pytest.mark.slow
def test_ddp_two_processes_cpu_gloo(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_ddp_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    st = torch.load(tmp_path / "ddp_final.pt")
    assert all(torch.isfinite(v).all() for v in st.values())
    m = CheckpointManager(tmp_path / "ddp").load_latest()
    assert m["step"] == 10 and m["identity"]["world"] == 2
