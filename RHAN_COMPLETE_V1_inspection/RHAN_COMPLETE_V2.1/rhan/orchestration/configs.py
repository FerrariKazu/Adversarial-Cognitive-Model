"""Typed configuration for a pipeline run: one ``DataConfig`` plus one config object per stage.

Every field has a smoke-scale default that runs on a CPU in seconds; real runs override them from YAML (``configs/**``).
Paths and other runtime-only fields are excluded from the experiment identity hash (see ``rhan.core.config.RUNTIME_FIELDS``), so a
Kaggle run and a local run of the same experiment share an identity.

Numbers here are *operating defaults*, never scientific thresholds: gate thresholds live in ``rhan.evaluation.gates`` and are None until
they are derived on development data (or preregistered) and frozen.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Type

from ..core.config import BaseConfig, read_config_file
from ..core.errors import ConfigError
from ..training.trainer import TrainConfig

SCOPES = ("smoke", "development")


def train_config(stage_id: str, seed: int, overrides: Optional[Mapping[str, Any]] = None, **defaults: Any) -> TrainConfig:
    """TrainConfig for a stage: library defaults < stage defaults < YAML overrides.  ``stage_id`` and ``seed`` are fixed by the runner."""
    d: Dict[str, Any] = dict(defaults)
    d.update(dict(overrides or {}))
    for k in ("stage_id", "seed"):
        d.pop(k, None)
    return TrainConfig.from_dict({**d, "stage_id": stage_id, "seed": int(seed)})


@dataclass(frozen=True)
class DataConfig(BaseConfig):
    kind: str = "synthetic"                  # synthetic | png | co3d | feature_store
    scope: str = "smoke"                     # smoke | development: written into every manifest and gate report
    # ---- synthetic generator (CPU smoke tests; carries no scientific weight)
    n_classes: int = 5
    seqs_per_class: int = 14
    frames: int = 10
    dim: int = 24
    side: int = 6
    data_seed: int = 0
    synthetic_class_sep: float = 1.6         # lower = harder (more errors: exercises the error-predictor / selective-risk paths)
    synthetic_noise: float = 0.8
    # ---- real data (never downloaded by this code)
    data_root: str = ""                      # runtime path (excluded from identity)
    cache_root: str = ""                     # runtime path of a pre-extracted feature store (excluded from identity)
    categories: Tuple[str, ...] = ()
    per_sequence: int = 12
    max_sequences_per_category: int = 0      # 0 = all
    class_names: Tuple[str, ...] = ()        # required for kind=feature_store
    degrade_kinds: Tuple[str, ...] = ()      # D-036 view degradation applied to EVERY image at extraction: any of occlusion | blur | lowres (empty = clean)
    degrade_p: float = 1.0                   # probability an image is degraded
    degrade_occlusion: Tuple[float, float] = (0.3, 0.6)   # occluded fraction of the image, uniform in this range
    degrade_blur_sigma: float = 2.5
    degrade_lowres_factor: int = 4
    degrade_seed: int = 0
    ood_categories: Tuple[str, ...] = ()     # co3d: categories HELD OUT of every split and of the class space (real novel-category shift test; found under data_root)
    ood_synthetic_classes: int = 0           # synthetic/png smoke only: extra generated classes used as the held-out set
    store_name: str = "features"
    # ---- encoder (kind != synthetic)
    encoder: str = "random-projection"       # random-projection (CPU stand-in) | dinov2-b14
    encoder_dim: int = 24
    encoder_image_size: int = 56
    encoder_weights_file: str = ""
    encoder_weights_sha256: str = ""
    grid: int = 4
    extract_batch: int = 32
    shard_rows: int = 128
    device: str = "auto"
    num_gpus: int = 0                        # extraction processes: 0 or 1 = this process; N >= 2 = N shard-parallel processes (one per GPU).  Runtime: not part of the identity
    # ---- splits (sequence-level; the unit of independence is the sequence)
    split_salt: str = "rhan-v1"
    frac_train: float = 0.60
    frac_dev: float = 0.15
    frac_calib: float = 0.10
    frac_test: float = 0.15

    def validate(self) -> None:
        if self.kind not in ("synthetic", "png", "co3d", "uco3d", "realiad", "feature_store"):
            raise ConfigError(f"unknown data kind {self.kind!r}")
        if self.scope not in SCOPES:
            raise ConfigError(f"scope must be one of {SCOPES}")
        if self.encoder not in ("random-projection", "dinov2-b14"):
            raise ConfigError(f"unknown encoder {self.encoder!r}")
        if abs(self.frac_train + self.frac_dev + self.frac_calib + self.frac_test - 1.0) > 1e-9:
            raise ConfigError("split fractions must sum to 1")
        if min(self.frac_train, self.frac_dev, self.frac_calib, self.frac_test) <= 0:
            raise ConfigError("every split fraction must be positive")
        if self.num_gpus < 0:
            raise ConfigError("num_gpus must be >= 0")
        if set(self.ood_categories) & set(self.categories):
            raise ConfigError(f"ood_categories overlap categories: {sorted(set(self.ood_categories) & set(self.categories))}")
        if self.ood_categories and self.kind != "co3d":
            raise ConfigError("ood_categories is for kind=co3d (use ood_synthetic_classes for the smoke generator)")
        try:
            self.degradation().validate()
        except ValueError as e:
            raise ConfigError(str(e)) from e
        if self.ood_synthetic_classes < 0:
            raise ConfigError("ood_synthetic_classes must be >= 0")
        if self.kind == "feature_store" and not self.class_names:
            raise ConfigError("kind=feature_store needs class_names")
        if self.scope == "development" and (self.kind == "synthetic" or (self.kind != "feature_store" and self.encoder == "random-projection")):
            raise ConfigError("scope='development' needs real data and the pinned frozen encoder: the synthetic generator and the random-projection stand-in "
                              "are smoke fixtures (scope='smoke')")

    def degradation(self):
        from ..encoders.degrade import DegradationSpec
        return DegradationSpec(tuple(self.degrade_kinds), float(self.degrade_p), (float(self.degrade_occlusion[0]), float(self.degrade_occlusion[1])),
                               float(self.degrade_blur_sigma), int(self.degrade_lowres_factor), int(self.degrade_seed))


@dataclass(frozen=True)
class SemanticConfig(BaseConfig):                      # S1
    feature: str = "cls"                               # cls | pmean | cls_pmean
    head_kind: str = "linear"
    hidden: int = 256
    dropout: float = 0.1
    label_smoothing: float = 0.0
    n_boot: int = 300
    train: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.feature not in ("cls", "pmean", "cls_pmean"):
            raise ConfigError("feature must be cls | pmean | cls_pmean")


@dataclass(frozen=True)
class ObjectsConfig(BaseConfig):                       # S2
    use_mask_supervision: bool = True                  # False: no mask head (full-image pooling only)
    mask_hidden: int = 64
    train_encoder: bool = False                        # contrastive multi-view object encoder (optional)
    encoder_dim: int = 24
    head_kind: str = "linear"
    n_boot: int = 300
    mask_train: Dict[str, Any] = field(default_factory=dict)
    encoder_train: Dict[str, Any] = field(default_factory=dict)
    head_train: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReliabilityConfig(BaseConfig):                   # S3
    logits_from: str = "S2"                            # S1 (global head) | S2 (object head)
    calibrator: str = "temperature"                    # primary calibrator (pre-specified): temperature | vector; the other is a diagnostic only
    max_ece: float = 0.05                              # documented default for DEVELOPMENT certificates; derivation says UNDERIVED
    cert_min_samples: int = 200                        # certificate evidence floors (defaults of default_calibration_criteria)
    cert_min_clusters: int = 20
    ece_bins: int = 15
    ensemble_members: int = 3                          # upstream head + (members - 1) newly trained heads
    ep_l2: float = 1e-2                                # error-predictor ridge
    target_coverage: float = 0.8                       # coverage at which the selective risk metric is read (documented default)
    target_risk: float = 0.20
    delta: float = 0.10
    shift_quantile: float = 0.95
    shift_sigma: float = 2.0                           # SIMULATED additive feature noise (in units of per-dimension TRAIN std) for the shift check
    crc_alpha: Optional[float] = None                  # conformal-risk-control level on the accepted-AND-wrong rate; None -> target_risk * target_coverage
    novelty_prior: float = 0.1                         # assumed share of incoming sequences from NOVEL categories (mixture risk control); a policy input, not an estimate
    novelty_alpha: float = 0.05                        # target for the mixture accepted-and-wrong rate: (1-prior) x in-distribution + prior x novel acceptance
    shift_aware_calibration: bool = True               # also fit a temperature on CALIB + noise-shifted CALIB and report both on clean and shifted DEV-B (diagnostic)
    min_clusters_per_half: int = 2                     # DEV is split by sequence into two halves; each needs this many sequences
    n_boot: int = 300
    ensemble_train: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.logits_from not in ("S1", "S2"):
            raise ConfigError("logits_from must be S1 or S2")
        if self.calibrator not in ("temperature", "vector"):
            raise ConfigError("calibrator must be temperature or vector")
        if not (0.0 < self.target_coverage <= 1.0):
            raise ConfigError("target_coverage must be in (0, 1]")
        if not (2 <= self.ensemble_members <= 10):
            raise ConfigError("ensemble_members must be in [2, 10]")
        if not (0.0 < self.novelty_prior < 1.0) or not (0.0 < self.novelty_alpha < 1.0):
            raise ConfigError("novelty_prior and novelty_alpha must be in (0, 1)")
        if self.crc_alpha is not None and not (0.0 < self.crc_alpha < 1.0):
            raise ConfigError("crc_alpha must be in (0, 1)")


@dataclass(frozen=True)
class EvidenceConfig(BaseConfig):                      # S4
    logits_from: str = "S2"
    max_prefix: int = 6                                # views per evaluation stream: prefixes 1..max_prefix are evaluated
    stream_order: str = "spread"                       # acquisition order of the decision protocol: spread | consecutive
    target_risk: float = 0.30
    delta: float = 0.20
    dep_boot: int = 40
    dep_l2: float = 1e-2
    monotone_dependence: bool = True                   # structural prior: more similar => not less dependent (coefficients >= 0)
    inject_frac: float = 0.34                          # share of a stream replaced by foreign-class observations in the contradiction test
    include_ablations: bool = True                     # extra pooling arms: independent, unconstrained-GLS, unit-gain raw/calibrated
    min_clusters_per_half: int = 2
    n_boot: int = 300
    demo_sequences: int = 3
    n_property_checks: int = 6
    n_eff_min: float = 1.5                             # documented design default (NOT derived): an acceptance needs this many effective independent views

    def validate(self) -> None:
        if self.logits_from not in ("S1", "S2"):
            raise ConfigError("logits_from must be S1 or S2")
        if self.stream_order not in ("spread", "consecutive"):
            raise ConfigError("stream_order must be spread or consecutive")
        if self.max_prefix < 2:
            raise ConfigError("max_prefix must be >= 2")
        if not (0.0 < self.inject_frac < 1.0):
            raise ConfigError("inject_frac must be in (0, 1)")
        if self.n_eff_min < 0.0:
            raise ConfigError("n_eff_min must be >= 0")


@dataclass(frozen=True)
class WorldConfig(BaseConfig):                         # S5
    feature_from: str = "S2"                           # S2 object features | S0 global CLS
    history: int = 3
    max_ahead: int = 2
    d_model: int = 48
    d_latent: int = 12
    n_members: int = 1
    vis_weight: float = 1.0
    n_boot: int = 300
    train_drop_prob: float = 0.2                       # missing-frame augmentation of TRAIN windows
    eval_drop_prob: float = 0.4                        # missing-frame stress windows (DEV-B), reported separately
    nominal_level: float = 0.95
    gru_baseline: bool = True
    train: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.feature_from not in ("S0", "S2"):
            raise ConfigError("feature_from must be S0 or S2")
        if not (0.0 <= self.train_drop_prob < 1.0 and 0.0 <= self.eval_drop_prob < 1.0):
            raise ConfigError("drop probabilities must be in [0, 1)")
        if self.n_members < 1:
            raise ConfigError("n_members must be >= 1")


@dataclass(frozen=True)
class ActionWorldConfig(BaseConfig):                   # S6 (simulator only: real data has no interventional actions, B-006)
    n_episodes: int = 240
    length: int = 8
    world_seed: int = 1
    n_classes: int = 6
    feat_dim: int = 24
    history: int = 3
    d_model: int = 48
    d_latent: int = 12
    max_ahead: int = 2
    noise_sigma: float = 1.0                           # simulator observation noise
    vis_floor: float = 0.05                            # object signal scales as vis_floor + vis_gain * visibility, so WHERE the camera looks matters
    vis_gain: float = 0.95
    n_boot: int = 300
    nominal_level: float = 0.95
    n_confounded_episodes: int = 60                    # negative control: a policy whose action is a function of the state must FAIL the audit
    train: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActiveConfig(BaseConfig):                        # S7
    n_episodes: int = 24                               # DEV sequences replayed (offline) / simulator episodes
    budget: float = 5.0
    n_samples: int = 12
    n_boot: int = 300
    sim_episodes: int = 24
    sim_budget: float = 8.0
    n_selection_episodes: int = 12                     # DEV-fit episodes used to pick the best MODEL-FREE baseline (never the evaluation episodes)
    policies: Tuple[str, ...] = ("random", "fixed_sweep", "max_uncertainty", "forecast_conf", "greedy_ig", "world_model")
    feature_from: str = "S2"                           # S2 (object features + object head) | S1 (global features + global head)

    def validate(self) -> None:
        if self.feature_from not in ("S1", "S2"):
            raise ConfigError("feature_from must be S1 or S2")
        missing = {"random", "greedy_ig", "world_model"} - set(self.policies)
        if missing:
            raise ConfigError(f"policies must include {sorted(missing)} (the G7 comparisons are against them)")


@dataclass(frozen=True)
class ControllerConfig(BaseConfig):                    # S8
    model: str = "rule_based"                          # rule_based | scripted | local_lm (needs local weights; B-010)
    n_episodes: int = 16
    budget: float = 5.0
    margin_nll: float = 0.05                           # non-inferiority margin: a documented default, NOT preregistered
    n_boot: int = 300
    margin_acc: float = 0.05                           # non-inferiority margin on accuracy: a documented default, NOT preregistered
    margin_spend: float = 0.0                          # third criterion: upper bound of the paired SPEND excess must be below this (cost units); 0 = not evaluated
    positive_control_rate: float = 0.10                # near-equivalent control: the deterministic rule, but this share of its choices takes the second-best candidate
    local_model_path: str = ""
    local_model_revision: str = ""                     # a pinned revision is mandatory for a real model
    local_device: str = "cpu"                          # cpu | cuda | cuda:0 ...
    local_dtype: str = ""                              # "" (library default) | float16 | bfloat16 | float32
    local_files_only: bool = True                      # False lets transformers download the pinned revision (Kaggle with Internet on)
    OMIT_IF_DEFAULT = ("prompt_version", "enable_thinking", "max_new_tokens", "stop_rule")          # V1 runs keep their identity (D-050)
    prompt_version: str = "v1"                         # v1 = the recorded V1 prompt (Granite never stopped); v2 states the stop contract (D-050)
    enable_thinking: Optional[bool] = None             # None = do not pass the switch; False = non-thinking mode for models whose chat template has one (e.g. Nanbeige)
    max_new_tokens: int = 160                          # generation cap per proposal; a reasoning model or a long rationale needs more (V1 had one truncated reply)
    stop_rule: str = "model"                           # model = the model may propose a stop (G8 as preregistered); enforced = the belief rule stops at ACCEPT, the model only picks views (EXPLORATORY, D-300)

    def validate(self) -> None:
        if self.model not in ("rule_based", "scripted", "local_lm"):
            raise ConfigError("model must be rule_based | scripted | local_lm")
        if self.prompt_version not in ("v1", "v2"):
            raise ConfigError("prompt_version must be v1 | v2")
        if self.max_new_tokens < 16:
            raise ConfigError("max_new_tokens must be >= 16")
        if self.stop_rule not in ("model", "enforced"):
            raise ConfigError("stop_rule must be model | enforced")
        if self.margin_spend < 0 or not (0.0 <= self.positive_control_rate < 1.0):
            raise ConfigError("margin_spend must be >= 0 and positive_control_rate in [0, 1)")


@dataclass(frozen=True)
class IntegratedConfig(BaseConfig):                    # S9
    cee_runs: int = 8                                  # W7: runs per truth (identification, out-of-space)
    cee_calibration_runs: int = 60                     # W7: runs per family for the simulation-based calibration check
    system_sequences: int = 16                         # integrated evaluation: DEV-eval sequences (one episode each)
    max_views: int = 6                                 # at most this many views per episode, the free initial view included
    budget: float = 5.0                                # acquisition cost cap for the ADDITIONAL views (base 1.0 + 0.5 x pose distance per view)
    repro_sequences: int = 6                           # episodes re-run from a freshly loaded system to check bit-for-bit reproducibility
    n_boot: int = 300
    # G9 protocol amendment (docs/G9_PROTOCOL_AMENDMENT.md). All OFF by default.
    cee_coverage_first: bool = False                   # run every candidate experiment once before the planner
    cee_samples_per_experiment: Optional[int] = None   # None keeps the testbed's 10
    cee_outside_cases: str = "design"                  # "design" (2 cases) | "all" (also the 4 held-out ones)

    OMIT_IF_DEFAULT = ("cee_coverage_first", "cee_samples_per_experiment", "cee_outside_cases")

    def validate(self) -> None:
        n = self.cee_samples_per_experiment
        if n is not None and n < 1:
            raise ConfigError("cee_samples_per_experiment must be at least 1")
        if self.cee_outside_cases not in ("design", "all"):
            raise ConfigError("cee_outside_cases must be 'design' or 'all'")


TRAIN_DICT_FIELDS = ("train", "mask_train", "encoder_train", "head_train", "ensemble_train")   # stage-config fields holding TrainConfig overrides

CORE_STAGE_CONFIGS: Dict[str, Type[BaseConfig]] = {
    "S0": DataConfig, "S1": SemanticConfig, "S2": ObjectsConfig, "S3": ReliabilityConfig, "S4": EvidenceConfig,
    "S5": WorldConfig, "S6": ActionWorldConfig, "S7": ActiveConfig, "S8": ControllerConfig, "S9": IntegratedConfig,
}
from .cfg_openset import OpenSetConfig  # noqa: E402  (extension stages live in their own config modules)
from .cfg_looped_wm import LoopedWMConfig  # noqa: E402
from .cfg_encoder_bench import EncoderBenchConfig  # noqa: E402
EXT_STAGE_CONFIGS: Dict[str, Type[BaseConfig]] = {"S10": OpenSetConfig, "S12": LoopedWMConfig, "S13": EncoderBenchConfig}
STAGE_CONFIGS: Dict[str, Type[BaseConfig]] = {**CORE_STAGE_CONFIGS, **EXT_STAGE_CONFIGS}


@dataclass(frozen=True)
class RunConfig(BaseConfig):
    name: str = "rhan-run"
    seed: int = 17
    data: Dict[str, Any] = field(default_factory=dict)
    stages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    max_session_seconds: Optional[float] = None
    session_safety_s: float = 20 * 60

    def data_config(self) -> DataConfig:
        return DataConfig.from_dict(dict(self.data))

    def stage_config(self, stage_id: str) -> BaseConfig:
        cls = STAGE_CONFIGS[stage_id]
        if stage_id == "S0":
            return self.data_config()
        return cls.from_dict(dict(self.stages.get(stage_id, {})))

    def validate(self) -> None:
        unknown = set(self.stages) - set(STAGE_CONFIGS)
        if unknown:
            raise ConfigError(f"unknown stage ids in config: {sorted(unknown)}")
        for sid in STAGE_CONFIGS:               # eager validation: a bad override is an error at load time, not at hour 4 of a session
            cfg = self.stage_config(sid)
            for name in TRAIN_DICT_FIELDS:      # nested optimizer settings are only turned into a TrainConfig when the stage runs: check them now
                if hasattr(cfg, name):
                    try:
                        train_config(sid, 0, getattr(cfg, name))
                    except ConfigError as e:
                        raise ConfigError(f"stages.{sid}.{name}: {e}") from e

    def identity_dict(self) -> Dict[str, Any]:
        """The experiment, RESOLVED: every stage's full configuration (defaults filled in, runtime-only fields removed at any depth).  Two run configs that
        differ only in a data path, a GPU count, a session limit, a checkpoint interval, or in whether a default value is written out, are the same run."""
        # extension stages count only when the run configures them: a V1 run config keeps its identity under V2 code
        sids = [s for s in STAGE_CONFIGS if s in CORE_STAGE_CONFIGS or s in self.stages]
        return {"name": self.name, "seed": self.seed, "stages": {sid: self.stage_config(sid).identity_dict() for sid in sids}}

    # ---------------------------------------------------------------------------------------------------- loading
    @staticmethod
    def from_run_dir(run_dir: str | Path) -> "RunConfig":
        """The resolved config a run was started with (``<run>/run_config.json``)."""
        p = Path(run_dir) / "run_config.json"
        if not p.exists():
            raise ConfigError(f"{run_dir} has no run_config.json: not a run directory")
        return RunConfig.from_dict(read_config_file(p))

    @staticmethod
    def from_file(path: str | Path, **overrides: Any) -> "RunConfig":
        """Load a run config.  ``include:`` pulls in per-subsystem YAMLs (each may carry ``stages:`` and ``data:`` blocks);
        the including file wins on conflicts, and later includes win over earlier ones."""
        d = _load_with_includes(Path(path))
        known = {f.name for f in fields(RunConfig)}
        extra = set(d) - known
        if extra:
            raise ConfigError(f"unknown run-config keys {sorted(extra)}")
        d.update(overrides)
        return RunConfig.from_dict(d)


def _read(path: Path) -> Dict[str, Any]:
    return read_config_file(path)


def _merge(base: Dict[str, Any], new: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in new.items():
        out[k] = _merge(out[k], v) if isinstance(v, Mapping) and isinstance(out.get(k), Mapping) else v
    return out


def _load_with_includes(path: Path, _seen: Tuple[Path, ...] = ()) -> Dict[str, Any]:
    path = path.resolve()
    if path in _seen:
        raise ConfigError(f"include cycle through {path}")
    d = _read(path)
    merged: Dict[str, Any] = {}
    for inc in d.pop("include", []) or []:
        p = Path(inc)
        if not p.is_absolute():
            p = (path.parent / p) if (path.parent / p).exists() else _find_up(path.parent, p)
        merged = _merge(merged, _load_with_includes(p, _seen + (path,)))
    return _merge(merged, d)


def _find_up(start: Path, rel: Path) -> Path:
    for base in (start, *start.parents):
        if (base / rel).exists():
            return base / rel
    raise ConfigError(f"included config {rel} not found from {start}")
