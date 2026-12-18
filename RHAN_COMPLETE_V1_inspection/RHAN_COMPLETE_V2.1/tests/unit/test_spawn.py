"""The single-controller multi-process launcher, on CPU with 2 gloo workers.  (NCCL on real T4s is not covered: blocker B-002.)"""
import time

import numpy as np
import pytest
import torch

from rhan.core.errors import ConfigError
from rhan.encoders.extract import extract_features, extract_features_parallel
from rhan.encoders.feature_store import FeatureStoreReader
from rhan.orchestration.configs import DataConfig
from rhan.orchestration.stage_data import make_adapter_from_dict
from rhan.perception.heads import HeadConfig, train_semantic_head
from rhan.training import SessionManager, TrainConfig, gpu
from rhan.training.spawn import SessionSpec, SpawnError, in_worker, resolve_procs, run_spawned


def test_workers_get_a_complete_torchrun_style_environment_and_a_working_process_group():
    envs = run_spawned("spawn_support:report_env", nprocs=2, backend="gloo", gather="all")
    assert [e["rank"] for e in envs] == [0, 1] and all(e["world"] == 2 and e["spawned"] and e["backend"] == "gloo" for e in envs)
    assert not in_worker()                                           # the controller is never marked as a worker
    sums = run_spawned("spawn_support:allreduce_sum", nprocs=2, backend="gloo", gather="all")
    assert all(s["sum"] == 3.0 and s["world"] == 2 and s["initialized"] for s in sums)     # 1 + 2 over the group


def test_gather_first_returns_rank_zero_only():
    r = run_spawned("spawn_support:report_env", nprocs=2, backend="gloo")
    assert r["rank"] == 0


def test_a_failing_worker_raises_in_the_controller_and_the_others_are_stopped():
    t0 = time.time()
    with pytest.raises(SpawnError, match="boom"):
        run_spawned("spawn_support:fail_on_rank_one", ("boom",), nprocs=2, backend="gloo")
    assert time.time() - t0 < 25                                     # rank 0 sleeps 30 s: it was terminated, not waited for


def test_a_stop_requested_in_the_controller_reaches_the_workers():
    t0 = time.time()
    out = run_spawned("spawn_support:wait_for_stop", (SessionSpec(None, 0.0),), nprocs=2, backend="gloo", gather="all",
                      stop_flag=lambda: time.time() - t0 > 1.0, poll_s=0.1)
    assert all(o is not None and o["reason"] == "stop requested by the controller" for o in out)


def test_nested_spawn_is_refused(monkeypatch):
    monkeypatch.setenv("RHAN_SPAWNED_WORKER", "1")
    with pytest.raises(SpawnError):
        run_spawned("spawn_support:report_env", nprocs=2)


def test_resolve_procs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_procs(0) == 1 and resolve_procs(2) == 2          # CPU: processes only on an explicit request
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_procs(0) == 2 and resolve_procs(2) == 2
    with pytest.raises(ConfigError, match="only 2 CUDA"):
        resolve_procs(3)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_procs(0) == 1                                     # one T4: a single process, no pretence of DDP


def test_ddp_procs_validation():
    assert TrainConfig(ddp="spawn", ddp_procs=2).ddp_procs == 2
    for bad in (dict(ddp_procs=1), dict(ddp_procs=-1), dict(ddp="sometimes")):
        with pytest.raises(ConfigError):
            TrainConfig(**bad)


def test_to_model_device_follows_the_model():
    """Validation tensors live on the CPU; a model being trained on cuda:N needs them there.  The 'meta' device stands in for 'not the CPU'."""
    m = torch.nn.Linear(3, 2).to("meta")
    x, y = torch.zeros(4, 3), torch.zeros(4, dtype=torch.long)
    moved = gpu.to_model_device(m, (x, None, {"y": y}))
    assert moved[0].device.type == "meta" and moved[1] is None and moved[2]["y"].device.type == "meta"
    assert gpu.to_model_device(torch.nn.Linear(3, 2), x) is x                          # same device: untouched


# ---------------------------------------------------------------------------------------------------------------------- DDP training through spawn
def _blobs(n=512, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    centres = rng.normal(0, 3.0, (k, d))
    return (centres[y] + rng.normal(0, 1.0, (n, d))).astype(np.float32), y


def _train(tmp_path, tag, max_steps=60, session=None, ddp="spawn"):
    x, y = _blobs()
    tc = TrainConfig(stage_id="t", seed=3, max_steps=max_steps, batch_size=32, lr=0.02, warmup_steps=5, eval_every_steps=20, checkpoint_every_steps=10,
                     log_every_steps=10, amp=False, ddp=ddp, ddp_procs=2)
    return train_semantic_head(x[:400], y[:400], x[400:], y[400:], HeadConfig(in_dim=8, n_classes=3), tc, tmp_path / tag, session=session), (x, y)


def test_ddp_spawn_trains_on_two_processes_and_returns_a_cpu_model(tmp_path):
    (model, res), (x, y) = _train(tmp_path, "ddp")
    assert res.status == "DONE" and res.world == 2 and res.step == 60
    assert next(model.parameters()).device.type == "cpu"
    assert float((model.logits_np(x).argmax(1) == y).mean()) > 0.9
    import json
    assert (tmp_path / "ddp" / "ckpt" / "best.pt").exists()
    assert json.loads((tmp_path / "ddp" / "ckpt" / "RUN_IDENTITY.json").read_text())["world"] == 2      # the identity a resume is checked against


def test_ddp_spawn_falls_back_to_one_process_when_there_is_one_device(tmp_path, monkeypatch):
    monkeypatch.setattr("rhan.training.spawn.resolve_procs", lambda n: 1)
    (model, res), _ = _train(tmp_path, "one")
    assert res.world == 1 and res.status == "DONE"                   # the result says how many processes trained it


def test_ddp_spawn_pause_and_resume_equals_an_uninterrupted_run(tmp_path):
    """A paused spawned run resumes from its rank-0 checkpoint and ends with the same weights as an uninterrupted spawned run (same world size)."""
    (ref, rres), _ = _train(tmp_path, "ref")
    (_, r1), _ = _train(tmp_path, "cut", session=SessionManager(max_seconds=0.0, safety_margin_s=0.0))     # stop at the first step boundary
    assert r1.status == "PAUSED" and r1.step < 60 and r1.world == 2
    (cut, r2), _ = _train(tmp_path, "cut")
    assert r2.status == "DONE" and r2.step == 60
    for (n, a), (_, b) in zip(ref.state_dict().items(), cut.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), n


def test_resuming_with_a_different_world_size_is_refused(tmp_path):
    from rhan.core.errors import ResumeError
    _train(tmp_path, "w", max_steps=20)
    x, y = _blobs()
    tc = TrainConfig(stage_id="t", seed=3, max_steps=40, batch_size=32, lr=0.02, warmup_steps=5, eval_every_steps=20, checkpoint_every_steps=10, amp=False,
                     ddp="off")
    with pytest.raises((ResumeError, ValueError)):
        train_semantic_head(x[:400], y[:400], x[400:], y[400:], HeadConfig(in_dim=8, n_classes=3), tc, tmp_path / "w")


# ---------------------------------------------------------------------------------------------------------------------- shard-parallel extraction
def _png_items(tmp_path):
    from rhan.datasets.synthetic import write_png_dataset
    root = tmp_path / "png"
    return write_png_dataset(root, n_classes=2, seqs=4, frames=6, size=24, seed=0), root


def _shard_hashes(store_root, name="features"):
    rd = FeatureStoreReader(store_root, name, verify=True)
    return sorted((s["shard_id"], tuple(sorted(s["files"].items()))) for s in rd.shards)


def test_two_extraction_processes_write_the_same_store_as_one(tmp_path):
    items, root = _png_items(tmp_path)
    cfg = DataConfig(kind="png", encoder="random-projection", encoder_dim=12, encoder_image_size=24, grid=2, shard_rows=8)
    one = extract_features(items, root, make_adapter_from_dict(cfg.to_dict()), tmp_path / "s1", shard_rows=8, grid=2, batch_size=8)
    two = extract_features_parallel(items, root, "rhan.orchestration.stage_data:make_adapter_from_dict", cfg.to_dict(), tmp_path / "s2", nprocs=2,
                                    shard_rows=8, grid=2, batch_size=8)
    assert one["shards_total"] == two["shards_total"] == 6 and not two["paused"] and two["remaining"] == [] and two["procs"] == 2
    assert two["shards_written"] == 6 and two["encoder_id"] == one["encoder_id"]
    assert _shard_hashes(tmp_path / "s1") == _shard_hashes(tmp_path / "s2")              # bit-identical shards, whoever wrote them


def test_parallel_extraction_resumes_a_store_left_by_a_single_process(tmp_path):
    items, root = _png_items(tmp_path)
    cfg = DataConfig(kind="png", encoder="random-projection", encoder_dim=12, encoder_image_size=24, grid=2, shard_rows=8)
    first = extract_features(items, root, make_adapter_from_dict(cfg.to_dict()), tmp_path / "s", shard_rows=8, grid=2, batch_size=8, max_shards=2)
    assert len(first["remaining"]) == 4
    rest = extract_features_parallel(items, root, "rhan.orchestration.stage_data:make_adapter_from_dict", cfg.to_dict(), tmp_path / "s", nprocs=2,
                                     shard_rows=8, grid=2, batch_size=8)
    assert rest["remaining"] == [] and rest["shards_written"] == 4                       # only the missing shards were computed
    ref = extract_features(items, root, make_adapter_from_dict(cfg.to_dict()), tmp_path / "ref", shard_rows=8, grid=2, batch_size=8)
    assert ref["remaining"] == [] and _shard_hashes(tmp_path / "s") == _shard_hashes(tmp_path / "ref")


def test_stage_s0_with_two_extraction_processes_has_the_same_data_identity(tmp_path):
    from rhan.orchestration.configs import RunConfig
    from rhan.orchestration.runner import PipelineRunner

    def run(tag, gpus):
        cfg = RunConfig(name="par", seed=2, data=dict(kind="png", encoder="random-projection", encoder_dim=12, encoder_image_size=24, grid=2, n_classes=3,
                                                     seqs_per_class=12, frames=6, shard_rows=16, extract_batch=16, num_gpus=gpus))
        r = PipelineRunner(tmp_path / tag, cfg).run_stage("S0")
        assert r.status.value == "DONE", r.message
        return r.manifest

    a, b = run("one", 0), run("two", 2)
    assert a["data_hash"] == b["data_hash"] and a["config_hash"] == b["config_hash"]     # num_gpus is a runtime field: same experiment
    assert a["metrics"]["store_merkle"] == b["metrics"]["store_merkle"] if "store_merkle" in a["metrics"] else True
