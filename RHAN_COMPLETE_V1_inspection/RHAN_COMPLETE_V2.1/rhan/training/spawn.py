"""Single-controller multi-process launcher: how one process uses both Kaggle T4s without making the whole pipeline rank-aware.

The pipeline runner is ONE process: it alone decides what is skipped, resumed or recorded, and it alone writes manifests.  Work that can use more
than one device is run by the function that needs it, in worker processes started here:

* **DDP training** - ``@ddp_spawnable`` on a training helper.  With ``TrainConfig.ddp == "spawn"`` the helper's own arguments are pickled, ``ddp_procs``
  workers are started with torchrun-style environment variables (RANK / WORLD_SIZE / LOCAL_RANK / MASTER_*), each worker runs the UNCHANGED helper (so each
  rank's ``StageTrainer`` builds its DDP wrapper, its sampler slice and its rank-0-only checkpoint/log writes exactly as under ``torchrun``), and rank 0's
  return value comes back to the controller through a file.  The controller then sees the same ``(model, TrainResult)`` as in a single-process run
  (the model on the CPU; ``TrainResult.world`` says how many processes trained it).
* **Shard-parallel feature extraction** - ``run_spawned(..., gather="all")``: shards are independent (``k % world == rank``), no collectives are needed.

Properties kept on purpose
  * a session stop requested in the controller (SIGTERM, time budget) reaches the workers through a stop file, so a spawned training pauses at a step
    boundary with a fresh checkpoint exactly like a single-process one;
  * a worker that raises makes ``run_spawned`` raise ``SpawnError`` in the controller (the other workers are terminated); nothing is retried silently;
  * the resume identity includes the world size (see ``training.checkpoint``): resuming on a different number of processes is refused, not guessed.

What is tested: the full mechanism on CPU with 2 gloo workers.  What is not: NCCL on real T4s (blocker B-002); ``rhan preflight --expect-gpus 2`` runs an NCCL
all-reduce smoke test on the target machine before a run.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import os
import pickle
import shutil
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ..core.errors import ConfigError, RHANError
from .session import SessionManager

SPAWNED_ENV = "RHAN_SPAWNED_WORKER"


class SpawnError(RHANError):
    """A worker process failed (its traceback is in the message) or the launcher itself could not run."""


def in_worker() -> bool:
    return os.environ.get(SPAWNED_ENV) == "1"


# ---------------------------------------------------------------------------------------------------------------------- session across processes
@dataclass
class SessionSpec:
    """What a worker needs to rebuild the controller's session: the time left and the safety margin (both measured at launch)."""
    remaining_s: Optional[float]
    safety_margin_s: float

    @staticmethod
    def of(session: SessionManager) -> "SessionSpec":
        return SessionSpec(session.remaining(), session.safety_margin_s)


@dataclass
class FileFlagSession(SessionManager):
    """A session that also stops when the controller creates ``stop_file`` (how a SIGTERM in the controller reaches its workers)."""
    stop_file: str = ""

    def should_stop(self) -> bool:
        if self.stop_file and Path(self.stop_file).exists():
            self._flag, self._stop_reason = True, "stop requested by the controller"
        return super().should_stop()


def _materialise(obj: Any, stop_file: str) -> Any:
    if isinstance(obj, SessionSpec):
        return FileFlagSession(max_seconds=obj.remaining_s, safety_margin_s=obj.safety_margin_s, stop_file=stop_file)
    if isinstance(obj, dict):
        return {k: _materialise(v, stop_file) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_materialise(v, stop_file) for v in obj)
    return obj


# ---------------------------------------------------------------------------------------------------------------------- the launcher
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_ref(ref: str) -> Callable:
    """``"package.module:qualified.name"`` -> the object."""
    mod, _, qual = ref.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.nn.Module):
        return obj.cpu()
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _worker(rank: int, nprocs: int, ref: str, payload: str, work: str, port: int, backend: Optional[str], env: Dict[str, str], stop_file: str) -> None:
    os.environ.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(nprocs), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                       SPAWNED_ENV: "1"})
    if backend:
        os.environ["RHAN_DIST_BACKEND"] = backend
    if (backend or ("nccl" if torch.cuda.is_available() else "gloo")) == "nccl":
        os.environ.setdefault("NCCL_IB_DISABLE", "1")          # single node: no InfiniBand probing (its absence is a common source of NCCL start-up errors)
    os.environ.update(env)
    with open(payload, "rb") as f:
        args, kwargs = pickle.load(f)
    args, kwargs = _materialise(args, stop_file), _materialise(kwargs, stop_file)
    try:
        out = resolve_ref(ref)(*args, **kwargs)
    finally:
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:                                      # noqa: BLE001 - never mask the real error with a teardown error
            pass
    tmp = Path(work) / f".result_{rank}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(_to_cpu(out), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, Path(work) / f"result_{rank}.pkl")


def run_spawned(target: str | Callable, args: Sequence[Any] = (), kwargs: Optional[Dict[str, Any]] = None, *, nprocs: int, backend: Optional[str] = None,
                gather: str = "first", stop_flag: Optional[Callable[[], bool]] = None, poll_s: float = 0.25, env: Optional[Dict[str, str]] = None) -> Any:
    """Run a module-level function in ``nprocs`` processes and return rank 0's result (``gather="first"``) or the list of every rank's result (``"all"``).

    ``target`` is a callable or a ``"module:qualname"`` string; arguments must be picklable.  ``stop_flag`` is polled in the controller (e.g.
    ``session.should_stop``); when it turns true the stop file is created and any ``SessionSpec`` argument becomes a session that sees it.
    """
    if gather not in ("first", "all"):
        raise ConfigError("gather must be 'first' or 'all'")
    if nprocs < 1:
        raise ConfigError("nprocs must be >= 1")
    if in_worker():
        raise SpawnError("run_spawned called from inside a spawned worker (nested spawn is not supported)")
    ref = target if isinstance(target, str) else f"{target.__module__}:{target.__qualname__}"
    work = Path(tempfile.mkdtemp(prefix="rhan-spawn-"))
    ctx = None
    try:
        payload = work / "payload.pkl"
        with open(payload, "wb") as f:
            pickle.dump((tuple(args), dict(kwargs or {})), f, protocol=pickle.HIGHEST_PROTOCOL)
        stop_file = work / "STOP"
        try:
            ctx = torch.multiprocessing.spawn(_worker, args=(nprocs, ref, str(payload), str(work), _free_port(), backend, dict(env or {}), str(stop_file)),
                                              nprocs=nprocs, join=False)
            while not ctx.join(timeout=poll_s):
                if stop_flag is not None and not stop_file.exists() and stop_flag():
                    stop_file.write_text("stop", encoding="utf-8")
        except BaseException as e:                              # noqa: BLE001 - includes KeyboardInterrupt: never leave orphan workers behind
            if ctx is not None:
                for p in ctx.processes:
                    if p.is_alive():
                        p.terminate()
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            raise SpawnError(f"worker process failed while running {ref}:\n{e}") from e
        results: List[Any] = []
        for r in range(nprocs):
            p = work / f"result_{r}.pkl"
            if p.exists():
                with open(p, "rb") as f:
                    results.append(pickle.load(f))
            else:
                results.append(None)
        if gather == "first":
            if results[0] is None and nprocs >= 1 and not (work / "result_0.pkl").exists():
                raise SpawnError(f"rank 0 produced no result for {ref}")
            return results[0]
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------------------- device counts
def resolve_procs(requested: int) -> int:
    """How many processes to start.  CUDA present: ``0`` = every visible device, an explicit number must not exceed them.
    CPU only: processes only on an explicit request >= 2 (tests, debugging) - never silently."""
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_cuda == 0:
        return requested if requested >= 2 else 1
    if requested == 0:
        return n_cuda
    if requested > n_cuda:
        raise ConfigError(f"{requested} processes requested but only {n_cuda} CUDA device(s) are visible")
    return requested


# ---------------------------------------------------------------------------------------------------------------------- the decorator
def ddp_spawnable(fn: Callable) -> Callable:
    """Make a training helper multi-GPU through the single-controller route (see the module docstring).

    The helper must take a ``TrainConfig`` argument; ``session`` and ``store`` arguments are handled (the session by ``SessionSpec``; the store stays in the
    controller and mirrors the checkpoints after the workers finish).  The wrapped function's behaviour is unchanged when ``ddp != "spawn"``, when only one
    device is available, and inside a worker.
    """
    from .trainer import TrainConfig                           # local import: trainer imports nothing from here
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if in_worker():
            return fn(*args, **kwargs)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        tc = next((v for v in bound.arguments.values() if isinstance(v, TrainConfig)), None)
        if tc is None or tc.ddp != "spawn":
            return fn(*args, **kwargs)
        n = resolve_procs(tc.ddp_procs)
        if n < 2:
            return fn(*args, **kwargs)                         # one device: a single process (TrainResult.world == 1 records it)
        session, store = bound.arguments.get("session"), bound.arguments.get("store")
        arguments = dict(bound.arguments)
        if "session" in arguments:
            arguments["session"] = None if session is None else SessionSpec.of(session)
        if "store" in arguments:
            arguments["store"] = None
        result = run_spawned(f"{fn.__module__}:{fn.__qualname__}", (), arguments, nprocs=n, stop_flag=None if session is None else session.should_stop)
        if store is not None and "run_dir" in bound.arguments:
            from .checkpoint import CheckpointManager
            CheckpointManager(bound.arguments["run_dir"], tc.keep_rolling).upload_all(store, tc.stage_id)
        return result

    return wrapper
