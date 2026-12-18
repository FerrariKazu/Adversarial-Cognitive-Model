"""GPU discovery, per-device memory monitoring and distributed helpers."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch


@dataclass
class DeviceInfo:
    index: int
    name: str
    total_mib: float
    capability: tuple


def discover_devices() -> List[DeviceInfo]:
    out = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append(DeviceInfo(i, p.name, p.total_memory / 2**20, (p.major, p.minor)))
    return out


def amp_dtype_for(devices: List[DeviceInfo]) -> torch.dtype:
    """Tesla T4 (sm_75) has no bf16 tensor cores: use fp16 + GradScaler."""
    if devices and all(d.capability >= (8, 0) for d in devices):
        return torch.bfloat16
    return torch.float16


def memory_snapshot() -> List[Dict[str, Any]]:
    snap = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            snap.append({"device": i, "allocated_mib": torch.cuda.memory_allocated(i) / 2**20,
                         "peak_mib": torch.cuda.max_memory_allocated(i) / 2**20,
                         "total_mib": torch.cuda.get_device_properties(i).total_memory / 2**20})
    else:
        try:
            import resource
            snap.append({"device": "cpu", "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
        except Exception:  # pragma: no cover
            pass
    return snap


def fits_single_t4(peak_mib: float, t4_mib: float = 15360.0, headroom: float = 0.9) -> bool:
    return peak_mib <= t4_mib * headroom


# --------------------------------------------------------------------------- distributed
@dataclass
class DistInfo:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    initialized: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(backend: Optional[str] = None) -> DistInfo:
    """Initialise from torchrun-style env vars; no-op (world=1) otherwise."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        import torch.distributed as dist
        backend = backend or os.environ.get("RHAN_DIST_BACKEND") or ("nccl" if torch.cuda.is_available() else "gloo")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        return DistInfo(dist.get_rank(), dist.get_world_size(), local, True)
    return DistInfo()


def barrier(d: DistInfo) -> None:
    if d.initialized:
        import torch.distributed as dist
        dist.barrier()


def any_flag(d: DistInfo, flag: bool, device) -> bool:
    """True on every rank if ANY rank raised the flag (consistent stop decisions)."""
    if not d.initialized:
        return flag
    import torch.distributed as dist
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def cleanup(d: DistInfo) -> None:
    if d.initialized:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


def model_device(model: torch.nn.Module) -> torch.device:
    """Device of a module's first parameter or buffer (CPU for a parameter-free module)."""
    for t in list(model.parameters()) + list(model.buffers()):
        return t.device
    return torch.device("cpu")


def to_model_device(model: torch.nn.Module, obj):
    """Move a tensor, or a dict / tuple / list of tensors, to the device the model lives on.  Validation closures hold CPU tensors; a model that is
    being trained on cuda:N needs them on cuda:N.  A no-op when the devices already agree."""
    dev = model_device(model)
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: to_model_device(model, v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(to_model_device(model, v) for v in obj)
    return obj
