"""The stage registry: what each stage is, what it consumes, which gates it supplies evidence for."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

from ..core.config import BaseConfig
from .context import StageContext, StageOutcome


def _req_s0(cfg: BaseConfig) -> Tuple[str, ...]:
    return ()


def _req_data(cfg: BaseConfig) -> Tuple[str, ...]:
    return ("S0",)


def _req_s3(cfg) -> Tuple[str, ...]:
    return ("S0", cfg.logits_from)


def _req_s4(cfg) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(("S0", cfg.logits_from, "S3")))


def _req_s5(cfg) -> Tuple[str, ...]:
    return ("S0", "S2") if cfg.feature_from == "S2" else ("S0",)


def _req_none(cfg) -> Tuple[str, ...]:
    return ()


def _req_s7(cfg) -> Tuple[str, ...]:
    return ("S0", "S2" if cfg.feature_from == "S2" else "S1", "S4", "S5") + (("S6",) if cfg.sim_episodes > 0 else ())


def _req_s8(cfg) -> Tuple[str, ...]:
    return ("S0", "S1", "S2", "S4", "S5", "S7")


def _req_s10(cfg) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(("S0", "S1", "S2", "S3")))


def _req_s12(cfg) -> Tuple[str, ...]:
    return ("S0", "S2") if cfg.feature_from == "S2" else ("S0",)


def _req_s13(cfg) -> Tuple[str, ...]:
    return ("S0",)


def _req_s9(cfg) -> Tuple[str, ...]:
    return ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    title: str
    subsystem: str
    gates: Tuple[str, ...]
    requires: Callable[[BaseConfig], Tuple[str, ...]]
    target: str                         # "module:function"
    trains: bool = False                # optimizer-step training inside (resumable at step granularity)
    needs_gpu_for_real_data: bool = False

    def run(self, ctx: StageContext) -> StageOutcome:
        mod, fn = self.target.split(":")
        return getattr(importlib.import_module(mod), fn)(ctx)


STAGES: Dict[str, StageSpec] = {s.stage_id: s for s in (
    StageSpec("S0", "Data, frozen-encoder features, splits, audit", "W0/datasets", ("G0", "G1"), _req_s0,
              "rhan.orchestration.stage_data:run_s0", needs_gpu_for_real_data=True),
    StageSpec("S1", "Semantic head on global features (Stage-1B-style per-view logits)", "W0", ("G1",), _req_data,
              "rhan.orchestration.stage_perception:run_s1", trains=True),
    StageSpec("S2", "Object-centric representation (mask head, pooling, object head)", "W1", ("G2",), _req_data,
              "rhan.orchestration.stage_perception:run_s2", trains=True),
    StageSpec("S3", "Per-observation reliability (calibration, error predictor, shift, selective risk)", "W2", ("G3",), _req_s3,
              "rhan.orchestration.stage_reliability:run_s3", trains=True),
    StageSpec("S4", "Evidence integration, dependence, belief revision, decision thresholds", "W3", ("G4", "G5"), _req_s4,
              "rhan.orchestration.stage_evidence:run_s4"),
    StageSpec("S5", "Predictive latent world model, passive (decoder-free)", "W4", ("G6",), _req_s5,
              "rhan.orchestration.stage_world:run_s5", trains=True),
    StageSpec("S6", "Predictive latent world model, action-conditioned (simulator only)", "W4", ("G6",), _req_none,
              "rhan.orchestration.stage_world:run_s6", trains=True),
    StageSpec("S7", "Active perception (equal-conditions policy comparison)", "W5", ("G7",), _req_s7,
              "rhan.orchestration.stage_active:run_s7"),
    StageSpec("S8", "Reasoning controller (propose-only, fail-closed, deterministic fallback)", "W6", ("G8",), _req_s8,
              "rhan.orchestration.stage_active:run_s8"),
    StageSpec("S9", "Causal experimental engine and integrated system", "W7/api", ("G9", "G10"), _req_s9,
              "rhan.orchestration.stage_integrated:run_s9"),
    # ---- V2 extension stages: not part of run_all; run with --stages S10 once their upstream stages are DONE
    StageSpec("S10", "Open-set rejection of unseen parts (leave-class-out threshold, novel-category evaluation)", "W2/open-set", ("G11",), _req_s10,
              "rhan.orchestration.stage_openset:run_s10"),
    StageSpec("S12", "Looped (weight-tied, multi-exit) world model: per-exit prediction error report", "W4/looped", (), _req_s12,
              "rhan.orchestration.stage_looped_wm:run_s12", trains=True),
    StageSpec("S13", "Encoder bench: report-only comparison of frozen encoders (licence-gated)", "W0/encoders", (), _req_s13,
              "rhan.orchestration.stage_encoder_bench:run_s13", needs_gpu_for_real_data=True),
)}
