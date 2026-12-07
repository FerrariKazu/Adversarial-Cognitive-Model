"""Generic resumable stage trainer (single device, single-node DDP, AMP, accumulation, checkpoint/resume).

Design points that make cross-session training safe:
  * the unit of progress is the *optimizer step*; checkpoints are only written at step boundaries,
    so sampler position, optimizer/scheduler/scaler state and RNG state are mutually consistent;
  * the data order is a pure function of (seed, epoch, batch index) — see ResumableBatchSampler;
  * identity (stage, config hash, data hash, seed, world size) is verified on resume;
  * a session-time guard produces a clean PAUSED exit (code 75) with a fresh checkpoint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from ..core.config import BaseConfig
from ..core.errors import ConfigError
from ..core.hashing import sha256_obj
from ..core.log import JsonlLogger
from ..core.seed import capture_rng_state, restore_rng_state, seed_everything
from . import gpu
from .checkpoint import CheckpointManager
from .sampler import ResumableBatchSampler
from .session import EXIT_DONE, EXIT_PAUSED, SessionManager

LossFn = Callable[[nn.Module, Dict[str, torch.Tensor]], Tuple[torch.Tensor, Dict[str, float]]]
EvalFn = Callable[[nn.Module], Dict[str, float]]


@dataclass(frozen=True)
class TrainConfig(BaseConfig):
    stage_id: str = "stage"
    seed: int = 17
    max_steps: int = 1000                    # optimizer steps
    batch_size: int = 128                    # per-device micro-batch
    grad_accum: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 50
    schedule: str = "cosine"                 # cosine | constant
    min_lr_frac: float = 0.01
    clip_norm: float = 1.0
    amp: bool = True
    gradient_checkpointing: bool = False
    ddp: str = "auto"                        # auto | off | on | spawn
    #   off    one process.   auto  DDP only when launched by torchrun.   on   auto + require world>1.
    #   spawn  the single-controller route: the training helper starts `ddp_procs` worker processes itself and returns rank 0's result (see training/spawn.py).
    ddp_procs: int = 0                       # spawn only: worker processes (0 = every visible CUDA device; fewer than 2 devices -> a single process)
    find_unused_parameters: bool = False
    eval_every_steps: int = 100
    checkpoint_every_steps: int = 100
    log_every_steps: int = 20
    keep_rolling: int = 3
    best_metric: str = "val_loss"
    best_mode: str = "min"                   # min | max
    patience_evals: int = 0                  # 0 = disabled
    max_session_seconds: Optional[float] = None
    session_safety_s: float = 20 * 60
    deterministic: bool = False
    num_workers: int = 0
    device: str = "auto"

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if isinstance(d.get("ddp"), bool):               # YAML 1.1 reads a bare `off` / `on` as a boolean: `ddp: off` must mean "off"
            d["ddp"] = "on" if d["ddp"] else "off"
        return super().from_dict(d)

    def validate(self) -> None:
        if self.best_mode not in ("min", "max") or self.schedule not in ("cosine", "constant"):
            raise ConfigError("invalid best_mode/schedule")
        if self.grad_accum < 1 or self.max_steps < 1 or self.batch_size < 1:
            raise ConfigError("invalid step/batch settings")
        if self.ddp not in ("auto", "off", "on", "spawn"):
            raise ConfigError("ddp must be auto | off | on | spawn")
        if self.ddp_procs < 0 or self.ddp_procs == 1:
            raise ConfigError("ddp_procs must be 0 (all visible devices) or >= 2")


@dataclass
class TrainResult:
    status: str                  # DONE | PAUSED
    step: int
    best_metric: Optional[float]
    last_metrics: Dict[str, float] = field(default_factory=dict)
    stop_reason: str = ""
    world: int = 1               # number of training processes that produced this result

    @property
    def exit_code(self) -> int:
        return EXIT_DONE if self.status == "DONE" else EXIT_PAUSED


class TensorDictDataset(torch.utils.data.Dataset):
    """In-memory dataset of aligned tensors (cached-feature training)."""

    def __init__(self, **tensors: torch.Tensor):
        lens = {len(v) for v in tensors.values()}
        if len(lens) != 1:
            raise ValueError(f"tensor lengths differ: { {k: len(v) for k, v in tensors.items()} }")
        self.t = tensors

    def __len__(self):
        return len(next(iter(self.t.values())))

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.t.items()}

    def get_batch(self, idx: Sequence[int]) -> Dict[str, torch.Tensor]:
        ix = torch.as_tensor(list(idx), dtype=torch.long)
        return {k: v[ix] for k, v in self.t.items()}

    def content_hash(self) -> str:
        from ..core.hashing import sha256_array
        return sha256_obj({k: sha256_array(v.cpu().numpy()) for k, v in sorted(self.t.items())})[:16]


def _lr_factor(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(cfg.warmup_steps, 1)
    if cfg.schedule == "constant":
        return 1.0
    t = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


class StageTrainer:
    def __init__(self, model: nn.Module, dataset, loss_fn: LossFn, cfg: TrainConfig, run_dir: str | Path,
                 eval_fn: Optional[EvalFn] = None, data_hash: str = "", session: Optional[SessionManager] = None,
                 store=None, store_prefix: str = "", logger: Optional[JsonlLogger] = None,
                 param_groups: Optional[Sequence[Dict[str, Any]]] = None, collate=None):
        self.model, self.dataset, self.loss_fn, self.cfg = model, dataset, loss_fn, cfg
        self.eval_fn, self.data_hash = eval_fn, data_hash
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.session = session or SessionManager(cfg.max_session_seconds, cfg.session_safety_s)
        self.store, self.store_prefix = store, store_prefix
        self.log = logger or JsonlLogger(self.run_dir / "train_log.jsonl", echo=False)
        self.param_groups = param_groups
        self.collate = collate
        self.ckpt = CheckpointManager(self.run_dir, cfg.keep_rolling)
        self.step = 0
        self.best: Optional[float] = None
        self.last_metrics: Dict[str, float] = {}
        self.evals_since_best = 0

    # ------------------------------------------------------------------ setup helpers
    def _device(self) -> torch.device:
        if self.cfg.device != "auto":
            return torch.device(self.cfg.device)
        return torch.device("cuda", self.dist.local_rank) if torch.cuda.is_available() else torch.device("cpu")

    def identity(self) -> Dict[str, Any]:
        return {"stage_id": self.cfg.stage_id, "config_hash": self.cfg.identity_hash(), "data_hash": self.data_hash,
                "seed": self.cfg.seed, "world": self.dist.world}

    def _build_optim(self, params) -> torch.optim.Optimizer:
        return torch.optim.AdamW(params, lr=self.cfg.lr, betas=self.cfg.betas, weight_decay=self.cfg.weight_decay)

    def _state(self, sampler) -> Dict[str, Any]:
        return {"model": self._unwrapped().state_dict(), "optim": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                "step": self.step, "sampler": sampler.state_dict(), "rng": capture_rng_state(), "best": self.best,
                "evals_since_best": self.evals_since_best, "identity": self.identity(), "last_metrics": self.last_metrics}

    def load_best_weights(self) -> bool:
        """Load the best-by-metric weights (hash-verified) into the model; False if no best checkpoint exists."""
        st = self.ckpt.load_best()
        if st is None:
            return False
        self._unwrapped().load_state_dict(st["model"])
        return True

    def _unwrapped(self) -> nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model

    def _batch(self, idx):
        if hasattr(self.dataset, "get_batch"):
            b = self.dataset.get_batch(idx)
        else:
            items = [self.dataset[i] for i in idx]
            b = self.collate(items) if self.collate else torch.utils.data.default_collate(items)
        return {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

    # ------------------------------------------------------------------ main loop
    def fit(self) -> TrainResult:
        """Train (or resume).  On return the model is the plain module on the CPU (DDP wrapper removed, GPU memory released): every consumer of a
        trained model in this code base feeds it numpy / CPU tensors, and a model left on cuda:N would fail there with a device mismatch."""
        try:
            return self._fit()
        finally:
            self._release()

    def _release(self) -> None:
        if not hasattr(self, "device"):
            return                                          # fit() failed before the device was chosen
        self.model = self._unwrapped().cpu()
        self.opt = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _fit(self) -> TrainResult:
        cfg = self.cfg
        self.dist = gpu.init_distributed() if cfg.ddp != "off" else gpu.DistInfo()
        if cfg.ddp == "on" and self.dist.world == 1:
            raise ConfigError("ddp='on' but world size is 1 (launch with torchrun --nproc_per_node=2)")
        self.device = self._device()
        seed_everything(cfg.seed + 0, cfg.deterministic)
        self.model.to(self.device)
        if cfg.gradient_checkpointing and hasattr(self._unwrapped(), "set_gradient_checkpointing"):
            self._unwrapped().set_gradient_checkpointing(True)
        if self.dist.initialized:
            ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=ids,
                                                             find_unused_parameters=cfg.find_unused_parameters)
        use_amp = cfg.amp and self.device.type == "cuda"
        self.amp_dtype = gpu.amp_dtype_for(gpu.discover_devices()) if use_amp else torch.float32
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp and self.amp_dtype == torch.float16)
        self.opt = self._build_optim(self.param_groups or [p for p in self.model.parameters() if p.requires_grad])
        sampler = ResumableBatchSampler(len(self.dataset), cfg.batch_size, cfg.seed, self.dist.rank, self.dist.world)
        sampler_iter = iter(sampler)

        # resume ------------------------------------------------------------------
        if self.dist.is_main:
            self.ckpt.write_identity(self.identity())
        gpu.barrier(self.dist)
        st = self.ckpt.load_latest(self.identity(), map_location="cpu")
        if st is not None:
            self._unwrapped().load_state_dict(st["model"])
            self.opt.load_state_dict(st["optim"])
            self.scaler.load_state_dict(st["scaler"])
            sampler.load_state_dict(st["sampler"])
            self.step, self.best, self.evals_since_best = st["step"], st["best"], st.get("evals_since_best", 0)
            restore_rng_state(st["rng"])
            self.last_metrics = st.get("last_metrics", {})
            self.log.event("resume", step=self.step, ckpt_identity=st["identity"])
        else:
            self.log.event("start", identity=self.identity(), device=str(self.device), amp=use_amp)

        self.model.train()
        while self.step < cfg.max_steps:
            lr = cfg.lr * _lr_factor(self.step, cfg)
            for g in self.opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            self.opt.zero_grad(set_to_none=True)
            agg: Dict[str, float] = {}
            for _ in range(cfg.grad_accum):
                batch = self._batch(next(sampler_iter))
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                    loss, metrics = self.loss_fn(self.model, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {self.step}: {loss.item()}")
                self.scaler.scale(loss / cfg.grad_accum).backward()
                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + float(v) / cfg.grad_accum
                agg["loss"] = agg.get("loss", 0.0) + float(loss.detach()) / cfg.grad_accum
            if cfg.clip_norm > 0:
                self.scaler.unscale_(self.opt)
                gn = float(nn.utils.clip_grad_norm_(self.model.parameters(), cfg.clip_norm))
                agg["grad_norm"] = gn
            self.scaler.step(self.opt)
            self.scaler.update()
            self.step += 1
            self.last_metrics = agg
            if self.dist.is_main and self.step % cfg.log_every_steps == 0:
                self.log.metrics(self.step, lr=lr, **agg)
            # evaluate ------------------------------------------------------------
            if self.eval_fn is not None and self.step % cfg.eval_every_steps == 0:
                self._do_eval(sampler)
                if cfg.patience_evals and self.evals_since_best >= cfg.patience_evals:
                    self.log.event("early_stop", step=self.step)
                    self._save(sampler)
                    return TrainResult("DONE", self.step, self.best, self.last_metrics, "early stop", self.dist.world)
            stop = gpu.any_flag(self.dist, self.session.should_stop(), self.device)
            if self.step % cfg.checkpoint_every_steps == 0 or stop or self.step >= cfg.max_steps:
                self._save(sampler)
            if stop and self.step < cfg.max_steps:
                self.log.event("paused", step=self.step, reason=self.session.reason)
                return TrainResult("PAUSED", self.step, self.best, self.last_metrics, self.session.reason, self.dist.world)
        if self.eval_fn is not None and self.step % cfg.eval_every_steps != 0:
            self._do_eval(sampler)
        self._save(sampler)
        gpu.barrier(self.dist)
        return TrainResult("DONE", self.step, self.best, self.last_metrics, "", self.dist.world)

    # ------------------------------------------------------------------ eval / save
    def _do_eval(self, sampler) -> None:
        self.model.eval()
        with torch.no_grad():
            m = self.eval_fn(self._unwrapped()) if self.dist.is_main else {}
        self.model.train()
        if not self.dist.is_main:
            return
        self.last_metrics = {**self.last_metrics, **{f"eval_{k}": v for k, v in m.items()}}
        self.log.metrics(self.step, **{f"eval_{k}": v for k, v in m.items()})
        cur = m.get(self.cfg.best_metric)
        if cur is None:
            return
        better = self.best is None or (cur < self.best if self.cfg.best_mode == "min" else cur > self.best)
        if better:
            self.best = float(cur)
            self.evals_since_best = 0
            self.ckpt.save_best(self._state(sampler), self.step, self.best)
        else:
            self.evals_since_best += 1

    def _save(self, sampler) -> None:
        if self.dist.is_main:
            self.ckpt.save_rolling(self._state(sampler), self.step)
            if self.store is not None:
                self.ckpt.upload_all(self.store, self.store_prefix or self.cfg.stage_id)
        gpu.barrier(self.dist)
