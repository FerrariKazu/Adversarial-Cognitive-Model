"""Throughput benchmark: single device vs single-node DDP, fp32 vs AMP, on the repository's own models.

Why it exists.  A Kaggle T4x2 session has two 15 GiB GPUs without NVLink.  Whether data-parallel training of a given stage is worth its synchronisation
cost is an empirical question, and for small heads it is usually "no": the second GPU is better used for feature extraction (``extract_features``
shards by rank) or for another seed.  This module MEASURES that on the hardware in use instead of assuming it.

What it reports: examples/second (global batch / median step time), median step time, peak memory per device, and a rule-based recommendation
(``recommend``).  What it deliberately does not report: wall-clock hours for a campaign.  Throughput is a measurement; hours would be an extrapolation
from a few dozen steps, and they would be wrong exactly where they matter (data loading, validation, checkpointing).

CPU: the fp32 single-process variant always runs; ``ddp_cpu_check=True`` additionally runs a 2-process gloo DDP pass, which verifies the harness
(not the speed-up: CPU processes share cores).  AMP and NCCL variants need CUDA devices.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from . import gpu

WORKLOADS = ("semantic_head", "world_model")
DDP_MIN_SPEEDUP = 1.3             # a heuristic for the recommendation, stated in the report; not a scientific threshold


@dataclass
class Variant:
    name: str
    world: int
    amp: bool
    device: str                    # "cpu" | "cuda"


@dataclass
class Measurement:
    variant: str
    world: int
    amp: bool
    device: str
    batch_per_device: int
    steps: int
    step_ms_median: float
    step_ms_p90: float
    examples_per_sec: float
    peak_mem_mib: Optional[float]
    final_loss: float
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


# ------------------------------------------------------------------------------------------------------------------ workloads
def make_workload(name: str, batch: int, feat_dim: int = 768, n_classes: int = 10, history: int = 4, seed: int = 0
                  ) -> Tuple[nn.Module, Callable[[int], Dict[str, torch.Tensor]], Callable[[nn.Module, Dict[str, torch.Tensor]], torch.Tensor]]:
    """-> (model, batch_fn(step) -> dict of CPU tensors, loss_fn(model, batch) -> scalar).  Data are random: the benchmark measures speed, not learning."""
    g = torch.Generator().manual_seed(seed)
    if name == "semantic_head":
        from ..perception import HeadConfig, SemanticHead
        model = SemanticHead(HeadConfig(in_dim=feat_dim, n_classes=n_classes, kind="mlp", hidden=512))
        model.fit_normalizer(torch.randn(256, feat_dim, generator=g))

        def batch_fn(step: int) -> Dict[str, torch.Tensor]:
            return {"x": torch.randn(batch, feat_dim, generator=g), "y": torch.randint(0, n_classes, (batch,), generator=g)}

        def loss_fn(m: nn.Module, b: Dict[str, torch.Tensor]) -> torch.Tensor:
            return nn.functional.cross_entropy(m(b["x"]).float(), b["y"])

        return model, batch_fn, loss_fn
    if name == "world_model":
        from ..world_model.predictor import PredictorConfig, WorldModel, world_loss
        model = WorldModel(PredictorConfig(feat_dim=feat_dim))
        model.norm.fit(torch.randn(256, feat_dim, generator=g), torch.randn(256, feat_dim, generator=g))

        def batch_fn(step: int) -> Dict[str, torch.Tensor]:
            return {"hx": torch.randn(batch, history, feat_dim, generator=g), "hpose": torch.randn(batch, history, 7, generator=g),
                    "hvis": torch.rand(batch, history, generator=g), "hdt": torch.rand(batch, history, generator=g), "hmask": torch.ones(batch, history, dtype=torch.bool),
                    "qpose": torch.randn(batch, 7, generator=g), "last_pose": torch.randn(batch, 7, generator=g), "qdt": torch.rand(batch, generator=g),
                    "last_x": torch.randn(batch, feat_dim, generator=g), "tx": torch.randn(batch, feat_dim, generator=g), "tvis": torch.rand(batch, generator=g)}

        def loss_fn(m: nn.Module, b: Dict[str, torch.Tensor]) -> torch.Tensor:
            return world_loss(m, b)[0]

        return model, batch_fn, loss_fn
    raise ValueError(f"unknown workload {name!r}; known: {WORKLOADS}")


# ------------------------------------------------------------------------------------------------------------------ measuring
def _loop(model: nn.Module, batch_fn, loss_fn, device: torch.device, amp: bool, steps: int, warmup: int, dist_world: int) -> Tuple[List[float], float, Optional[float]]:
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    dtype = gpu.amp_dtype_for(gpu.discover_devices()) if use_amp else torch.float32
    times: List[float] = []
    loss_v = float("nan")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(warmup + steps):
        b = {k: v.to(device, non_blocking=True) for k, v in batch_fn(i).items()}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            loss = loss_fn(model, b)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
        loss_v = float(loss.detach())
    peak = float(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else None
    return times, loss_v, peak


def _summarise(v: Variant, times: List[float], loss: float, peak: Optional[float], batch: int, notes: List[str]) -> Measurement:
    ms = np.array(times) * 1000.0
    med = float(np.median(ms))
    return Measurement(v.name, v.world, v.amp, v.device, batch, len(times), med, float(np.percentile(ms, 90)), float(batch * v.world / (med / 1000.0)), peak, loss, notes)


def measure_single(workload: str, v: Variant, batch: int, steps: int, warmup: int, seed: int = 0) -> Measurement:
    dev = torch.device("cuda:0" if v.device == "cuda" else "cpu")
    model, batch_fn, loss_fn = make_workload(workload, batch, seed=seed)
    times, loss, peak = _loop(model, batch_fn, loss_fn, dev, v.amp, steps, warmup, 1)
    return _summarise(v, times, loss, peak, batch, [])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world: int, port: int, workload: str, v: Variant, batch: int, steps: int, warmup: int, seed: int, out: str) -> None:
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank)})
    import torch.distributed as dist
    backend = "nccl" if v.device == "cuda" else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world)
    try:
        if v.device == "cuda":
            torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}" if v.device == "cuda" else "cpu")
        model, batch_fn, loss_fn = make_workload(workload, batch, seed=seed + rank)
        model.to(dev)
        ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if v.device == "cuda" else None)
        times, loss, peak = _loop(ddp, batch_fn, loss_fn, dev, v.amp, steps, warmup, world)
        dist.barrier()
        if rank == 0:
            Path(out).write_text(json.dumps(_summarise(v, times, loss, peak, batch, ["rank-0 timings; the global batch is world x per-device batch"]).to_dict()), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def measure_ddp(workload: str, v: Variant, batch: int, steps: int, warmup: int, seed: int = 0) -> Measurement:
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as td:
        out = str(Path(td) / "m.json")
        mp.spawn(_ddp_worker, args=(v.world, _free_port(), workload, v, batch, steps, warmup, seed, out), nprocs=v.world, join=True)
        return Measurement(**json.loads(Path(out).read_text(encoding="utf-8")))


# ------------------------------------------------------------------------------------------------------------------ recommendation
def recommend(ms: List[Measurement], n_gpus: int, t4_mib: float = 15360.0) -> Dict[str, Any]:
    """Rule-based and transparent: DDP only when it measurably beats the best single-device variant by DDP_MIN_SPEEDUP; AMP only when it measurably helps."""
    by = {m.variant: m for m in ms}
    rec: Dict[str, Any] = {"rule": f"DDP is recommended only if its examples/s exceed the best single-device variant's by >= {DDP_MIN_SPEEDUP}x", "n_gpus": n_gpus}
    singles = [m for m in ms if m.world == 1]
    best_single = max(singles, key=lambda m: m.examples_per_sec) if singles else None
    ddp = [m for m in ms if m.world > 1 and m.device == "cuda"]
    if best_single is None:
        rec["use"] = "no measurement"
        return rec
    rec["best_single_device"] = best_single.variant
    if "single_fp32" in by and "single_amp" in by:
        rec["amp_speedup"] = by["single_amp"].examples_per_sec / by["single_fp32"].examples_per_sec
        rec["amp"] = bool(rec["amp_speedup"] >= 1.05)
    if ddp:
        d = max(ddp, key=lambda m: m.examples_per_sec)
        rec["ddp_speedup_vs_best_single"] = d.examples_per_sec / best_single.examples_per_sec
        rec["use"] = d.variant if rec["ddp_speedup_vs_best_single"] >= DDP_MIN_SPEEDUP else best_single.variant
        if rec["use"] != d.variant:
            rec["note"] = "the second GPU is better spent on sharded feature extraction (rank/world) or on a second seed than on gradient synchronisation for this workload"
    else:
        rec["use"] = best_single.variant
        if n_gpus < 2:
            rec["note"] = "fewer than two CUDA devices: no DDP variant was measured"
    if best_single.peak_mem_mib is not None:
        rec["peak_mem_mib"] = best_single.peak_mem_mib
        rec["fits_single_t4"] = gpu.fits_single_t4(best_single.peak_mem_mib, t4_mib)
    return rec


def run_benchmark(workload: str = "semantic_head", batch: int = 256, steps: int = 30, warmup: int = 5, ddp_cpu_check: bool = False, seed: int = 0) -> Dict[str, Any]:
    devs = gpu.discover_devices()
    ms: List[Measurement] = []
    ms.append(measure_single(workload, Variant("single_fp32", 1, False, "cuda" if devs else "cpu"), batch, steps, warmup, seed))
    if devs:
        ms.append(measure_single(workload, Variant("single_amp", 1, True, "cuda"), batch, steps, warmup, seed))
        if len(devs) >= 2:
            ms.append(measure_ddp(workload, Variant(f"ddp{len(devs)}_amp", len(devs), True, "cuda"), batch, steps, warmup, seed))
    if ddp_cpu_check:
        ms.append(measure_ddp(workload, Variant("ddp2_cpu_harness_check", 2, False, "cpu"), batch, steps, warmup, seed))
    return {"workload": workload, "batch_per_device": batch, "steps": steps, "warmup": warmup, "devices": [d.__dict__ for d in devs], "torch": torch.__version__,
            "measurements": [m.to_dict() for m in ms], "recommendation": recommend([m for m in ms if "harness_check" not in m.variant], len(devs)),
            "caveats": ["random data: speed, not learning; one short run per variant: use the ratios, not the absolute numbers",
                        "no wall-clock-hours estimate is made (throughput is measured, a campaign length is not)"] +
                       (["no CUDA device: only the CPU fp32 variant (and optionally the gloo harness check) ran; nothing here says anything about T4 speed"] if not devs else [])}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="rhan-benchmark", description=__doc__.split("\n\n")[0])
    ap.add_argument("--workload", choices=WORKLOADS, default="semantic_head")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--ddp-cpu-check", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = run_benchmark(a.workload, a.batch_size, a.steps, a.warmup, a.ddp_cpu_check)
    text = json.dumps(rep, indent=2, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
