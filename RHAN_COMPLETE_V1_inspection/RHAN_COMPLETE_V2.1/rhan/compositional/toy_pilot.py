"""WP12b toy-image sanity pilot (generated data only; never evidence).

This module is the reproducible configuration and sanity-check runner for the
controlled-combination toy path.  It builds one complete generated corpus, uses
the split-plan ``train`` split as the complete training corpus with nested
80/40/20 base-group rungs, uses the split-plan development splits as the shared
evaluation set, reserves ``toy_reserved_holdout`` opaquely, fits the inductive
k-means codebook from training features only, trains the four-query
``maskpool_pred`` decoder on training-scene ground-truth masks only, and trains
the seven arms at two head sizes.  It fixes no threshold and never changes the
G12 gate verdict, which stays BLOCKED.
"""
from __future__ import annotations

import copy
import hashlib
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..core.hashing import sha256_file, sha256_obj
from ..core.seed import derive_seed
from ..encoders.adapters import DINOV2_B14_REVISION
from .baselines import (ARM_NAMES, DIAGNOSTIC_ARM_NAMES, arm_parameter_breakdown, assign_to_codebook,
                        build_arm, fit_kmeans_codebook, kmeans_128_centers)
from .corpus import ToyCorpus, build_pilot_corpus
from .generator import (TOY_COLORS, TOY_MATERIALS, TOY_SHAPES, ToyScene, answer_question,
                        encode_question, generate_questions, question_vocab)
from .image_features import (FrozenDinoV2Backbone, StubBackbone, _mask_patch_fractions,
                             extract_batch, extract_image_features)
from .manifest import DEV_SPLIT_NAMES, build_toy_experiment_manifest, validate_toy_experiment_manifest
from .mask_decoder import (MASK_QUERIES, ObjectMaskDecoder, decode_predicted_masks, pool_predicted_objects, predict_object_masks,
                           segmentation_quality_from_predictions, train_mask_decoder)
from .splits import assert_sealed_untouched, scene_relation_combos, validate_split_plan

HARNESS_VERSION = "g12-toy-sanity/2"
DEV_SPLITS = DEV_SPLIT_NAMES
DINOV2_WEIGHTS_SHA256 = "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"


@dataclass(frozen=True)
class ToyPilotConfig:
    seed: int = 7
    n_train_groups_per_rung: int = 500
    n_eval_groups_per_split: int = 200
    views_per_scene: int = 1
    n_objects: int = 4
    image_size: int = 224
    patch_size: int = 16
    backbone_dim: int = 64
    backbone: str = "stub"                      # stub | dinov2
    weights_file: str = ""
    weights_sha256: str = ""
    device: str = "cpu"
    batch_size: int = 8                         # feature extraction
    train_batch_size: int = 64                  # head optimiser minibatch
    max_steps: int = 200
    min_steps: int = 10
    patience: int = 20
    min_delta: float = 1.0e-4
    lr: float = 3e-4                             # 1e-2 left every learned arm at chance
    train_fractions: Tuple[float, ...] = (0.8, 0.4, 0.2)
    holdout_fraction: float = 0.2
    n_held_relations: int = 4
    sealed_fraction: float = 0.3
    oracle_min_acceptance: float = 1.0
    min_coverage: float = 0.5
    head_sizes: Tuple[str, ...] = ("small", "large")
    kmeans_n_clusters: int = 128
    mask_decoder_hidden: int = 128
    mask_num_heads: int = 4
    mask_decoder_steps: int = 600
    mask_decoder_lr: float = 3e-4
    bootstrap_resamples: int = 200
    include_transductive_diagnostic: bool = True
    collect_predictions: bool = False

    def config_hash(self) -> str:
        return sha256_obj(asdict(self))


@dataclass(frozen=True)
class _Sample:
    scene_id: str
    question_index: int
    q_vec: np.ndarray
    label: int
    text: str


def _source_hashes() -> Dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    out = {}
    for rel in ("rhan/compositional/generator.py", "rhan/compositional/image_features.py",
                "rhan/compositional/baselines.py", "rhan/compositional/mask_decoder.py",
                "rhan/compositional/manifest.py", "rhan/compositional/corpus.py",
                "rhan/compositional/toy_pilot.py"):
        p = root / rel
        if p.is_file():
            out[rel] = sha256_file(p)
    return out


def _scene_data(scenes: Sequence[ToyScene], backbone: Any, cfg: ToyPilotConfig) -> Dict[str, Any]:
    """Extract frozen features for VISIBLE scenes only (never reserved scenes)."""
    data: Dict[str, Any] = {}
    ordered = sorted(scenes, key=lambda s: s.scene_id)
    chunk = max(1, int(cfg.batch_size))
    # Patch tokens are the largest array of the run.  They live in an unlinked temporary file (TMPDIR)
    # so the operating system can page them out instead of running out of memory.
    store: Optional[np.memmap] = None
    row = 0
    for start in range(0, len(ordered), chunk):
        batch = ordered[start:start + chunk]
        images = [sc.image for sc in batch]
        masks_list = [[sc.masks[o.id] for o in sc.objects] for sc in batch]
        results = extract_batch(backbone, images, masks_list, min_coverage=cfg.min_coverage)
        for sc, res in zip(batch, results):
            centers = None
            if cfg.include_transductive_diagnostic:
                km_seed = derive_seed("g12-kmeans", cfg.seed, sc.scene_id)
                centers = kmeans_128_centers(res.patch_tokens[None, ...], n_clusters=cfg.kmeans_n_clusters,
                                             seed=km_seed)[0].astype(np.float16)
            obj_features = np.stack([o.vector for o in res.objects], axis=0).astype(np.float32)
            gh, gw = res.grid
            gt_masks = np.stack([_mask_patch_fractions(sc.masks[o.id], gh, gw).reshape(-1)
                                 for o in sc.objects], axis=0).astype(np.float32)
            questions = generate_questions(sc)
            q_vecs = np.stack([encode_question(t) for t, _ in questions], axis=0).astype(np.float32)
            if store is None:
                store = np.memmap(tempfile.TemporaryFile(), dtype=np.float16, mode="w+",
                                  shape=(len(ordered),) + tuple(res.patch_tokens.shape))
            store[row] = res.patch_tokens                          # half precision; widened per batch
            data[sc.scene_id] = {
                "patch": store[row],
                "centers": centers,
                "objects": obj_features,
                "gt_masks": gt_masks,
                "questions": [t for t, _ in questions],
                "q_vecs": q_vecs,
                "labels": np.asarray([a for _, a in questions], dtype=np.int64),
                "low_coverage": [bool(o.low_coverage) for o in res.objects],
                "coverages": [float(o.coverage) for o in res.objects],
            }
            row += 1
    return data


def _samples_for_scenes(scenes: Sequence[ToyScene], data: Dict[str, Any]) -> List[_Sample]:
    out: List[_Sample] = []
    for sc in sorted(scenes, key=lambda s: s.scene_id):
        d = data[sc.scene_id]
        for qi, text in enumerate(d["questions"]):
            out.append(_Sample(sc.scene_id, qi, d["q_vecs"][qi], int(d["labels"][qi]), text))
    return out


def _collate(arm: str, samples: Sequence[_Sample], data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    q = torch.tensor(np.stack([s.q_vec for s in samples]), dtype=torch.float32)
    out: Dict[str, torch.Tensor] = {"q": q}
    if arm in ("dense_xattn", "dense_reduced", "maskpool_pred"):
        # maskpool_pred intentionally receives patch tokens and question tokens only:
        # no ground-truth masks, oracle object features, or evaluation labels.
        out["patch"] = torch.tensor(np.stack([data[s.scene_id]["patch"] for s in samples]), dtype=torch.float32)
    elif arm == "kmeans_128":
        out["kmeans_feature"] = torch.tensor(
            np.stack([data[s.scene_id]["kmeans_feature"] for s in samples]), dtype=torch.float32)
    elif arm == "kmeans_128_transductive":
        out["centers"] = torch.tensor(
            np.stack([data[s.scene_id]["centers"] for s in samples]), dtype=torch.float32)
    elif arm == "maskpool_gt":
        out["objects"] = torch.tensor(np.stack([data[s.scene_id]["objects"] for s in samples]), dtype=torch.float32)
    return out


def _forward(arm: str, model: Any, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    if arm == "prior_only":
        return model(batch["q"])
    if arm in ("dense_xattn", "dense_reduced", "maskpool_pred"):
        return model(batch["patch"], batch["q"])
    if arm == "kmeans_128":
        return model(batch["kmeans_feature"], batch["q"])
    if arm == "kmeans_128_transductive":
        return model(batch["centers"], batch["q"])
    if arm == "maskpool_gt":
        return model(batch["objects"], batch["q"])
    raise RuntimeError(f"arm {arm!r} has no learned forward")


def _device_of(model: Any) -> torch.device:
    return next(model.parameters()).device


def _scene_pooled(model: Any, sid: str, data: Dict[str, Any]) -> torch.Tensor:
    """Pooled predicted-object features for one scene, cached on the arm (valid because its decoder is frozen)."""
    cache = model.__dict__.setdefault("_pooled_cache", {})
    if sid not in cache:
        with torch.no_grad():
            tokens = torch.tensor(data[sid]["patch"], dtype=torch.float32, device=_device_of(model))
            probs = predict_object_masks(model.decoder, tokens)
            cache[sid] = pool_predicted_objects(tokens, probs, decode_predicted_masks(probs))["pooled"].detach()
    return cache[sid]


def _logits(arm: str, model: Any, samples: Sequence[_Sample], data: Dict[str, Any]) -> torch.Tensor:
    device = _device_of(model)
    if arm == "maskpool_pred" and model.decoder_frozen_for_downstream:
        q = torch.tensor(np.stack([s.q_vec for s in samples]), dtype=torch.float32, device=device)
        pooled = torch.stack([_scene_pooled(model, s.scene_id, data) for s in samples], dim=0)
        return model.head(torch.cat([pooled, q], dim=-1))
    batch = {k: v.to(device) for k, v in _collate(arm, samples, data).items()}
    return _forward(arm, model, batch)


def _predict_probs(arm: str, model: Any, samples: Sequence[_Sample], data: Dict[str, Any],
                   batch_size: int = 64) -> np.ndarray:
    if not samples:
        return np.zeros((0,), dtype=np.float32)
    out: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(samples), bs):
            out.append(torch.sigmoid(_logits(arm, model, samples[start:start + bs], data)).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def _eval_loss(arm: str, model: Any, samples: Sequence[_Sample], data: Dict[str, Any],
               batch_size: int) -> float:
    if not samples:
        return 0.0
    ys = torch.tensor(np.asarray([s.label for s in samples], dtype=np.float32), dtype=torch.float32)
    probs = np.clip(_predict_probs(arm, model, samples, data, batch_size=batch_size), 1e-6, 1 - 1e-6)
    loss = -(ys.numpy() * np.log(probs) + (1.0 - ys.numpy()) * np.log(1.0 - probs))
    return float(loss.mean())


def _train_arm(arm: str, head_size: str, samples: Sequence[_Sample], data: Dict[str, Any],
               cfg: ToyPilotConfig, tag: str, *, val_samples: Sequence[_Sample],
               val_split: str = "dev-in", trained_decoder: Optional[ObjectMaskDecoder] = None,
               patch_dim: Optional[int] = None
               ) -> Tuple[Any, Dict[str, Any]]:
    """Train one arm with a stated convergence stopping rule on a validation split.

    Every arm gets the same optimizer, learning rate, minibatch size, maximum
    number of optimizer steps and early-stopping patience.  The model with the
    best validation BCE is restored.  The validation split is never used for
    gradient steps.
    """
    torch.manual_seed(derive_seed("g12-toy-arm", cfg.seed, tag, head_size))
    rng = np.random.default_rng(int(derive_seed("g12-toy-arm-batch", cfg.seed, tag, head_size)))
    q_dim = len(question_vocab())
    p_dim = int(patch_dim if patch_dim is not None else cfg.backbone_dim)
    model = build_arm(arm, patch_dim=p_dim, q_dim=q_dim, n_objects=cfg.n_objects,
                      head_size=head_size, n_clusters=cfg.kmeans_n_clusters,
                      mask_decoder_hidden=cfg.mask_decoder_hidden, mask_decoder_heads=cfg.mask_num_heads)
    if arm == "maskpool_pred":
        if trained_decoder is None:
            raise RuntimeError("maskpool_pred needs a decoder trained on training-scene masks")
        model.decoder.load_state_dict(trained_decoder.state_dict())
        model.freeze_decoder()  # frozen before downstream QA relation-head training
        trainable = list(model.head.parameters())
    else:
        trainable = list(model.parameters())
    model.to(cfg.device)
    opt = torch.optim.Adam(trainable, lr=float(cfg.lr))
    max_steps = max(1, int(cfg.max_steps))
    min_steps = min(max_steps, max(1, int(cfg.min_steps)))
    patience = max(1, int(cfg.patience))
    bs = max(1, int(cfg.train_batch_size))
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    stale = 0
    stop_reason = "max_steps"
    val_history: List[Dict[str, float]] = []
    steps_run = 0
    for step in range(1, max_steps + 1):
        steps_run = step
        order = rng.permutation(len(samples)) if samples else np.zeros((0,), dtype=np.int64)
        model.train()
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            y = torch.tensor(np.asarray([samples[int(i)].label for i in idx], dtype=np.float32),
                             dtype=torch.float32, device=cfg.device)
            opt.zero_grad()
            logits = _logits(arm, model, [samples[int(i)] for i in idx], data)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            opt.step()
        model.eval()
        if step >= min_steps or (step % max(1, min(5, patience)) == 0):
            vl = _eval_loss(arm, model, val_samples, data, batch_size=max(bs, 8))
            val_history.append({"step": float(step), "val_bce": float(vl)})
            if vl < best_loss - float(cfg.min_delta):
                best_loss = vl
                best_step = step
                stale = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if step >= min_steps and stale >= patience:
                stop_reason = "early_stop_patience"
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "stopping_rule": ("minibatch Adam; monitor validation BCE on " + str(val_split) +
                          f"; stop after {patience} evaluations without improvement > {cfg.min_delta}; "
                          f"max_steps={max_steps}, min_steps={min_steps}; restore best validation step"),
        "val_split": str(val_split),
        "max_steps": int(max_steps),
        "min_steps": int(min_steps),
        "patience": int(patience),
        "min_delta": float(cfg.min_delta),
        "batch_size": int(bs),
        "lr": float(cfg.lr),
        "steps_run": int(steps_run),
        "best_step": int(best_step),
        "best_val_bce": float(best_loss) if best_loss != float("inf") else None,
        "stop_reason": stop_reason,
        "n_train_samples": int(len(samples)),
        "n_val_samples": int(len(val_samples)),
        "val_history": val_history,
        "same_budget_for_every_arm": True,
    }
    model.training_info = info
    return model, info


def _predict(arm: str, model: Any, samples: Sequence[_Sample], data: Dict[str, Any],
             toy_by_id: Dict[str, ToyScene], batch_size: int = 64) -> np.ndarray:
    if arm == "oracle_attrs":
        return np.asarray([answer_question(toy_by_id[s.scene_id], s.text) for s in samples], dtype=np.int64)
    if not samples:
        return np.zeros((0,), dtype=np.int64)
    probs = _predict_probs(arm, model, samples, data, batch_size=batch_size)
    return (probs >= 0.5).astype(np.int64)


def _fit_inductive_codebook(train_scene_ids: Sequence[str], data: Dict[str, Any],
                            cfg: ToyPilotConfig, tag: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit the k-means codebook from training-scene patch tokens only.

    ``data`` may contain development scenes, but this helper never reads any
    scene outside ``train_scene_ids``.  Development features are only assigned
    later to the returned frozen codebook.
    """
    ids = sorted(str(s) for s in train_scene_ids)
    if not ids:
        raise ValueError("training scene ids must not be empty")
    tokens: Optional[np.ndarray] = None
    for index, sid in enumerate(ids):
        if sid not in data:
            raise ValueError(f"training scene {sid!r} is missing from data")
        patch = np.asarray(data[sid]["patch"])
        if patch.ndim != 2:
            raise ValueError("scene patch features must have shape (P, D)")
        n_patch = patch.shape[0]
        if tokens is None:                       # one allocation, no list of per-scene copies
            tokens = np.empty((len(ids) * n_patch, patch.shape[1]), dtype=np.float32)
        tokens[index * n_patch:(index + 1) * n_patch] = patch
    seed = int(derive_seed("g12-kmeans-codebook", cfg.seed, tag))
    codebook = fit_kmeans_codebook(tokens, n_clusters=cfg.kmeans_n_clusters, seed=seed)
    info: Dict[str, Any] = {
        "fit_split": "train",
        "fit_scene_ids": ids,
        "n_fit_tokens": int(tokens.shape[0]),
        "feature_dim": int(tokens.shape[1]),
        "k_requested": int(cfg.kmeans_n_clusters),
        "k_effective": int(codebook.shape[0]),
        "seed": seed,
        "frozen": True,
        "codebook_sha256": hashlib.sha256(np.ascontiguousarray(codebook, dtype=np.float32).tobytes()).hexdigest(),
    }
    return codebook, info


def _partition_content(scenes: Sequence[ToyScene]) -> Dict[str, Any]:
    questions = [q for sc in scenes for q in generate_questions(sc)]
    attr = sum(1 for text, _ in questions if text.startswith("attribute "))
    rel = sum(1 for text, _ in questions if text.startswith("relation "))
    true = sum(int(ans) for _, ans in questions)
    return {
        "n_groups": int(len({sc.group_id for sc in scenes})),
        "n_scenes": int(len(scenes)),
        "n_views": int(len(scenes)),
        "n_object_instances": int(len({(sc.group_id, o.id) for sc in scenes for o in sc.objects})),
        "n_object_observations": int(sum(len(sc.objects) for sc in scenes)),
        "n_questions": int(len(questions)),
        "n_attribute_questions": int(attr),
        "n_relation_questions": int(rel),
        "n_true_answers": int(true),
        "n_false_answers": int(len(questions) - true),
    }


def _bootstrap_group_interval(correct: np.ndarray, totals: np.ndarray, *, resamples: int,
                              seed: int, level: float = 0.95) -> Tuple[Optional[float], Optional[float]]:
    if len(totals) == 0 or int(totals.sum()) == 0 or int(resamples) < 2:
        return None, None
    rng = np.random.default_rng(int(seed))
    n = len(totals)
    vals = np.empty(int(resamples), dtype=np.float64)
    for i in range(int(resamples)):
        idx = rng.integers(0, n, n)
        denom = int(totals[idx].sum())
        vals[i] = (float(correct[idx].sum()) / denom) if denom else float("nan")
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None, None
    alpha = (1.0 - float(level)) / 2.0
    lo, hi = np.percentile(vals, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi)


def _split_metrics(arm: str, model: Any, split_scenes: Sequence[ToyScene], data: Dict[str, Any],
                   toy_by_id: Dict[str, ToyScene], *, cfg: Optional[ToyPilotConfig] = None,
                   tag: str = "", split_name: str = "", collect_predictions: bool = False
                   ) -> Optional[Dict[str, Any]]:
    if not split_scenes:
        return None
    samples = _samples_for_scenes(split_scenes, data)
    if not samples:
        return {"accuracy": None, "n_questions": 0, "n_scenes": len(split_scenes),
                "n_groups": len({s.group for s in split_scenes})}
    labels = np.asarray([s.label for s in samples], dtype=np.int64)
    batch_size = max(8, int(cfg.batch_size) if cfg is not None else 64)
    pred = _predict(arm, model, samples, data, toy_by_id, batch_size=batch_size)
    scene_group = {sc.scene_id: sc.group_id for sc in split_scenes}
    group_order = sorted({scene_group[s.scene_id] for s in samples})
    gidx = {g: i for i, g in enumerate(group_order)}
    correct = np.zeros(len(group_order), dtype=np.int64)
    totals = np.zeros(len(group_order), dtype=np.int64)
    for s, p, y in zip(samples, pred, labels):
        gi = gidx[scene_group[s.scene_id]]
        totals[gi] += 1
        correct[gi] += int(p == y)
    resamples = int(cfg.bootstrap_resamples) if cfg is not None else 0
    lo, hi = _bootstrap_group_interval(
        correct, totals, resamples=resamples,
        seed=int(derive_seed("g12-bootstrap", cfg.seed if cfg is not None else 0, tag, split_name, arm)))
    out: Dict[str, Any] = {
        "accuracy": float((pred == labels).mean()),
        "ci_low": lo,
        "ci_high": hi,
        "bootstrap_resamples": int(resamples),
        "bootstrap_level": 0.95,
        "bootstrap_unit": "scene_group",
        "n_questions": int(len(samples)),
        "n_scenes": int(len(split_scenes)),
        "n_groups": int(len(group_order)),
    }
    if collect_predictions:
        out["predictions"] = [
            {"question_id": f"{s.scene_id}:q{s.question_index:04d}",
             "scene_id": s.scene_id, "group_id": scene_group[s.scene_id],
             "question_index": int(s.question_index), "text": s.text,
             "label": int(y), "prediction": int(p)}
            for s, p, y in zip(samples, pred, labels)
        ]
    return out


def _train_rung_mask_decoder(train_scenes: Sequence[ToyScene], data: Dict[str, Any],
                             cfg: ToyPilotConfig, tag: str, *, patch_dim: Optional[int] = None
                             ) -> Tuple[ObjectMaskDecoder, Dict[str, Any]]:
    torch.manual_seed(derive_seed("g12-mask-decoder-init", cfg.seed, tag))
    decoder = ObjectMaskDecoder(patch_dim=int(patch_dim if patch_dim is not None else cfg.backbone_dim),
                                n_queries=MASK_QUERIES, hidden=cfg.mask_decoder_hidden,
                                num_heads=cfg.mask_num_heads)
    ordered = sorted(train_scenes, key=lambda s: s.scene_id)
    patches = torch.from_numpy(np.stack([data[s.scene_id]["patch"] for s in ordered]))
    gt_masks = [torch.tensor(data[s.scene_id]["gt_masks"], dtype=torch.float32) for s in ordered]
    decoder.to(cfg.device)
    patches, gt_masks = patches.to(cfg.device).float(), [g.to(cfg.device) for g in gt_masks]
    train_info = train_mask_decoder(decoder, patches, gt_masks, steps=cfg.mask_decoder_steps,
                                    lr=cfg.mask_decoder_lr,
                                    seed=derive_seed("g12-mask-decoder-train", cfg.seed, tag))
    decoder.cpu().eval()
    decoder.requires_grad_(False)
    h = hashlib.sha256()
    for key, value in sorted(decoder.state_dict().items()):
        h.update(key.encode("utf-8"))
        h.update(value.detach().cpu().numpy().tobytes())
    info = {
        "train_scene_ids": sorted(s.scene_id for s in ordered),
        "n_train_scenes": len(ordered),
        "n_queries": int(decoder.n_queries),
        "n_train_gt_masks": int(sum(int(g.shape[0]) for g in gt_masks)),
        "eval_masks_used": False,
        "eval_gt_isolation": True,
        "frozen_before_downstream_head": True,
        "steps": int(cfg.mask_decoder_steps),
        "lr": float(cfg.mask_decoder_lr),
        "loss_initial": train_info["loss_initial"],
        "loss_final": train_info["loss_final"],
        "loss_history": train_info["loss_history"],
        "decoder_params": int(sum(p.numel() for p in decoder.parameters())),
        "decoder_sha256": h.hexdigest(),
    }
    return decoder, info


def _segmentation_quality_for_split(decoder: ObjectMaskDecoder, split_scenes: Sequence[ToyScene],
                                    data: Dict[str, Any]) -> Dict[str, Any]:
    """Score predicted masks against dev GT masks separately from downstream QA accuracy."""
    ordered = sorted(split_scenes, key=lambda s: s.scene_id)
    agg = {
        "n_scenes": len(ordered),
        "n_gt_masks": 0,
        "n_pred_masks": 0,
        "matched_pairs": 0,
        "n_true_positive_masks": 0,
        "mean_matched_iou_sum": 0.0,
        "weighted_coverage_sum": 0.0,
        "weighted_confidence_sum": 0.0,
        "weighted_query_count": 0,
        "n_empty": 0,
        "n_duplicate": 0,
        "n_low_coverage": 0,
        "n_low_confidence": 0,
        "n_low_quality": 0,
        "n_scenes_with_fallback": 0,
    }
    for sc in ordered:
        if not sc.scene_id in data:
            raise RuntimeError(f"visible evaluation scene {sc.scene_id} is missing from data")
        probs = predict_object_masks(decoder, torch.tensor(data[sc.scene_id]["patch"], dtype=torch.float32))
        gt = torch.tensor(data[sc.scene_id]["gt_masks"], dtype=torch.float32)
        q = segmentation_quality_from_predictions(probs, gt)
        agg["n_gt_masks"] += int(q["n_gt_masks"])
        agg["n_pred_masks"] += int(q["n_pred_masks"])
        agg["matched_pairs"] += int(q["matched_pairs"])
        agg["n_true_positive_masks"] += int(q["n_true_positive_masks"])
        agg["mean_matched_iou_sum"] += float(q["mean_matched_iou"]) * int(q["matched_pairs"])
        agg["weighted_coverage_sum"] += float(q["mean_coverage"]) * int(q["n_pred_masks"])
        agg["weighted_confidence_sum"] += float(q["mean_confidence"]) * int(q["n_pred_masks"])
        agg["weighted_query_count"] += int(q["n_pred_masks"])
        agg["n_empty"] += int(q["n_empty"])
        agg["n_duplicate"] += int(q["n_duplicate"])
        agg["n_low_coverage"] += int(q["n_low_coverage"])
        agg["n_low_confidence"] += int(q["n_low_confidence"])
        agg["n_low_quality"] += int(q["n_low_quality"])
        agg["n_scenes_with_fallback"] += int(bool(q["fallback_required"]))
    matched = agg["matched_pairs"]
    nq = agg["weighted_query_count"]
    return {
        "n_scenes": int(agg["n_scenes"]),
        "n_gt_masks": int(agg["n_gt_masks"]),
        "n_pred_masks": int(agg["n_pred_masks"]),
        "matched_pairs": int(matched),
        "n_true_positive_masks": int(agg["n_true_positive_masks"]),
        "detection_recall_iou50": (agg["n_true_positive_masks"] / agg["n_gt_masks"]) if agg["n_gt_masks"] else 0.0,
        "prediction_precision_iou50": (agg["n_true_positive_masks"] / agg["n_pred_masks"]) if agg["n_pred_masks"] else 0.0,
        "mean_matched_iou": (agg["mean_matched_iou_sum"] / matched) if matched else 0.0,
        "mean_coverage": (agg["weighted_coverage_sum"] / nq) if nq else 0.0,
        "mean_confidence": (agg["weighted_confidence_sum"] / nq) if nq else 0.0,
        "n_empty": int(agg["n_empty"]),
        "n_duplicate": int(agg["n_duplicate"]),
        "n_low_coverage": int(agg["n_low_coverage"]),
        "n_low_confidence": int(agg["n_low_confidence"]),
        "n_low_quality": int(agg["n_low_quality"]),
        "n_scenes_with_fallback": int(agg["n_scenes_with_fallback"]),
        "fallback_required_any": bool(agg["n_scenes_with_fallback"] > 0),
    }


def _rungs_strictly_nested(rungs: Sequence[Dict[str, Any]], key: str) -> bool:
    prev: Optional[set] = None
    for rung in rungs:
        cur = set(rung.get(key, []))
        if prev is not None and not (cur < prev):
            return False
        prev = cur
    return True


IMAGE_ARMS = ("dense_xattn", "dense_reduced", "maskpool_pred", "maskpool_gt", "kmeans_128")


def every_rung_learns(rung_results: Sequence[Dict[str, Any]], labels: Sequence[int]) -> Tuple[bool, float]:
    """Harness health check: in every rung at least one image arm must beat "always answer the majority class".

    Uses the lower confidence bound of dev-in accuracy. Returns (ok, majority rate). Not a gate threshold:
    a run in which nothing learns cannot compare representations.
    """
    share = float(np.mean(labels)) if len(labels) else 0.5
    majority = max(share, 1.0 - share)
    ok = bool(rung_results) and all(
        any(head["metrics"]["dev-in"]["ci_low"] > majority
            for arm in IMAGE_ARMS for head in rung["arms"].get(arm, {}).values() if "metrics" in head)
        for rung in rung_results)
    return ok, majority


def run_toy_pilot(cfg: Optional[ToyPilotConfig] = None) -> Dict[str, Any]:
    """Run the WP12b toy sanity pilot and return a strict-JSON payload."""
    cfg = cfg or ToyPilotConfig()
    if cfg.n_objects < 2:
        raise ValueError("n_objects must be at least 2 for relation questions")
    if cfg.backbone not in ("stub", "dinov2"):
        raise ValueError("backbone must be 'stub' or 'dinov2'")

    # One generated corpus meeting the configured size targets.  The split-plan
    # train split is the complete training corpus; dev splits are shared across
    # combination-fraction rungs; reserved IDs stay opaque.
    corpus: ToyCorpus = build_pilot_corpus(
        seed=cfg.seed, train_fractions=tuple(cfg.train_fractions),
        holdout_fraction=float(cfg.holdout_fraction),
        n_train_groups_per_rung=int(cfg.n_train_groups_per_rung),
        n_eval_groups_per_split=int(cfg.n_eval_groups_per_split),
        image_size=int(cfg.image_size), views_per_scene=int(cfg.views_per_scene),
        n_objects=int(cfg.n_objects), n_held_relations=int(cfg.n_held_relations),
        sealed_fraction=float(cfg.sealed_fraction))
    eval_scenes = corpus.scenes
    plan = corpus.plan
    ladder = corpus.ladder
    held = list(ladder.held_out)
    held_set = set(held)
    held_rel = list(corpus.held_relations)
    instance_holdout = list(corpus.instance_holdout)
    eval_fixture = [s.to_fixture_scene() for s in eval_scenes]
    issues = validate_split_plan(plan, eval_fixture)
    reserved_hash_before = plan.sealed_hash
    reserved_ids = sorted({sid for ids in plan.sealed.values() for sid in ids})

    manifest = build_toy_experiment_manifest(
        eval_scenes, plan, seed=cfg.seed, train_fractions=cfg.train_fractions,
        holdout_fraction=cfg.holdout_fraction,
        n_train_scenes_per_rung=int(cfg.n_train_groups_per_rung))
    manifest_problems = validate_toy_experiment_manifest(manifest, eval_scenes, plan)
    train_ids = sorted(plan.splits.get("train", ()))
    dev_ids = sorted({sid for name in DEV_SPLITS for sid in plan.splits.get(name, ())})
    dev_ids_set = set(dev_ids)
    unused_ids = sorted(plan.unused)

    # Visible scenes = train + dev (unused identities are accounted but not used;
    # reserved contents are never extracted, tokenized, trained or scored).
    visible_ids = sorted(set(train_ids) | set(dev_ids))
    toy_all = {sc.scene_id: sc for sc in eval_scenes}
    toy_by_id = {sid: toy_all[sid] for sid in visible_ids}
    train_scenes_full = [toy_by_id[sid] for sid in train_ids]
    by_split = {name: [toy_by_id[sid] for sid in sorted(plan.splits.get(name, ()))]
                for name in ("train", *DEV_SPLITS)}
    unused_scenes = [toy_all[sid] for sid in unused_ids]

    frozen_info: Optional[Dict[str, Any]] = None
    if cfg.backbone == "dinov2":
        if not cfg.weights_file or len(str(cfg.weights_sha256)) != 64:
            raise ValueError("DINOv2 backbone needs an owner-supplied local weights_file and 64-hex weights_sha256")
        backbone: Any = FrozenDinoV2Backbone(
            image_size=int(cfg.image_size), weights_file=str(cfg.weights_file),
            weights_sha256=str(cfg.weights_sha256), device=str(cfg.device),
            batch_size=int(cfg.batch_size), revision=DINOV2_B14_REVISION)
        backbone._load()
        frozen_info = backbone.frozen_report()
        if (frozen_info.get("model_training") is not False
                or frozen_info.get("all_requires_grad_false") is not True
                or int(frozen_info.get("n_trainable_params", -1)) != 0):
            raise RuntimeError("DINOv2 backbone is not frozen")
    else:
        backbone = StubBackbone(patch_size=cfg.patch_size, dim=cfg.backbone_dim, seed=cfg.seed)
    data = _scene_data([toy_by_id[sid] for sid in visible_ids], backbone, cfg)
    assert not (set(reserved_ids) & set(data.keys()))
    assert not (set(reserved_ids) & set(visible_ids))
    patch_dim = int(data[visible_ids[0]]["patch"].shape[1])
    grid_tokens = int(data[visible_ids[0]]["patch"].shape[0])

    # --- split-plan invariants
    eval_partition_names = ("train", *DEV_SPLITS)
    eval_scene_sets = {name: {sc.scene_id for sc in by_split[name]} for name in eval_partition_names}
    eval_group_sets = {name: {sc.group_id for sc in by_split[name]} for name in eval_partition_names}
    eval_scene_ids_disjoint = all(
        not (eval_scene_sets[a] & eval_scene_sets[b])
        for i, a in enumerate(eval_partition_names) for b in eval_partition_names[i + 1:])
    eval_groups_disjoint = all(
        not (eval_group_sets[a] & eval_group_sets[b])
        for i, a in enumerate(eval_partition_names) for b in eval_partition_names[i + 1:])
    required_splits_present = all(bool(by_split[name]) for name in ("train", "dev-in", "dev-comp-easy", "dev-comp-hard"))
    all_splits_present = required_splits_present and all(bool(by_split[name]) for name in DEV_SPLITS)

    # --- reservation / toy_reserved_holdout isolation
    used_ids = set(train_ids) | set(sid for name in DEV_SPLITS for sid in plan.splits.get(name, ()))
    reserved_untouched = False
    reserved_error = ""
    try:
        assert_sealed_untouched(plan, sorted(used_ids))
        reserved_untouched = (not (set(reserved_ids) & used_ids)
                              and not (set(reserved_ids) & set(data.keys()))
                              and manifest["toy_reserved_holdout"]["contents_inspected"] is False)
    except Exception as exc:  # noqa: BLE001
        reserved_error = str(exc)
    reserved_hash_unchanged = (plan.sealed_hash == reserved_hash_before == manifest["toy_reserved_holdout"]["hash"])
    reserved_contents_inspected = False

    # --- held-out combination / relation / instance checks on training and dev
    held_rel_set = set(held_rel)
    inst_set = set(instance_holdout)
    held_out_absent_from_train = all(
        all(o.attribute_triple() not in held_set for o in sc.objects) for sc in train_scenes_full)
    held_out_relations_absent_from_train = all(
        not (set(scene_relation_combos(sc.to_fixture_scene())) & held_rel_set) for sc in train_scenes_full)
    held_out_instances_absent_from_train = all(
        not (inst_set & set(sc.instance_ids)) for sc in train_scenes_full)
    unfamiliar_scenes = by_split["dev-in"] + by_split["dev-instance"]
    held_out_objects_absent_from_dev_familiar = all(
        all(o.attribute_triple() not in held_set for o in sc.objects) for sc in unfamiliar_scenes)
    held_out_relations_absent_from_dev_familiar = all(
        not (set(scene_relation_combos(sc.to_fixture_scene())) & held_rel_set) for sc in unfamiliar_scenes)
    held_out_instances_absent_from_dev_in = all(
        not (inst_set & set(sc.instance_ids)) for sc in by_split["dev-in"])
    train_eval_disjoint = not (set(train_ids) & set(dev_ids))
    train_group_ids = {sc.group_id for sc in train_scenes_full}
    eval_group_ids = {sc.group_id for sc in by_split["dev-in"] + by_split["dev-comp-easy"] +
                      by_split["dev-comp-hard"] + by_split["dev-comp-rel"] + by_split["dev-instance"]}
    groups_disjoint = not (eval_group_ids & train_group_ids)

    # --- manifest properties
    manifest_valid = len(manifest_problems) == 0
    tr_manifest = manifest["training"]
    rung_defs = tr_manifest["rungs"]
    dev_scene_ids = set(manifest["development"]["scene_ids"])
    dev_question_ids = set(manifest["development"]["question_ids"])
    manifest_complete = (manifest.get("all_scenes_accounted") is True and
                         (set(tr_manifest["scene_ids"]) | set(manifest["development"]["scene_ids"]) |
                          set(manifest["unused"]["scene_ids"]) | set(manifest["toy_reserved_holdout"]["scene_ids"]))
                         == {sc.scene_id for sc in eval_scenes} and
                         (set(tr_manifest["scene_ids"]) | set(dev_ids) | set(unused_ids) |
                          set(manifest["toy_reserved_holdout"]["scene_ids"])) == {sc.scene_id for sc in eval_scenes})
    manifest_training_is_plan_train = (tr_manifest.get("source") == "split_plan_train_split" and
                                       set(tr_manifest.get("scene_ids", [])) == set(train_ids) and
                                       tr_manifest.get("is_all_training_scenes") is True)
    manifest_no_external = (tr_manifest.get("external_training_scenes") == [] and
                            all(set(r.get("scene_ids", [])) <= set(train_ids) for r in rung_defs))
    manifest_identities_complete = (
        all(set(rec) >= {"scene_id", "group_id", "view_id", "view_identity", "instance_ids",
                         "object_instance_ids", "question_ids"}
            for rec in tr_manifest.get("scene_records", []) + manifest["development"].get("scene_records", []))
        and all(q.get("provenance") == "GENERATED"
                for q in tr_manifest.get("questions", []) + manifest["development"].get("questions", [])))
    ladder_allowed = {f"rung-{int(round(float(r['train_fraction']) * 100))}": set(r["train_allowed"])
                      for r in ladder}
    rungs_combination_allowed = bool(rung_defs) and all(
        {tuple(t) for t in rung.get("train_allowed_combinations", rung.get("train_allowed", []))}
        == ladder_allowed.get(rung.get("name")) for rung in rung_defs)
    allowed_sets = [set(ladder_allowed.get(rung.get("name"), set())) for rung in rung_defs]
    rungs_allowed_nested = all(
        allowed_sets[i + 1] < allowed_sets[i] for i in range(len(allowed_sets) - 1))
    rungs_equal_counts = (len({int(r.get("n_scenes", -1)) for r in rung_defs}) == 1
                          and len({int(r.get("n_questions", -1)) for r in rung_defs}) == 1
                          and all(int(r.get("n_scenes", 0)) == int(cfg.n_train_groups_per_rung) for r in rung_defs))
    rung_values_ok = True
    rung_combos_ok = True
    for rung in rung_defs:
        allowed = {tuple(t) for t in rung.get("train_allowed_combinations", rung.get("train_allowed", []))}
        vals: set = set()
        for sid in rung.get("scene_ids", []):
            sc = toy_by_id.get(sid)
            if sc is None:
                rung_combos_ok = False
                continue
            for o in sc.objects:
                triple = o.attribute_triple()
                if triple in held_set or triple not in allowed:
                    rung_combos_ok = False
                vals.add(("color", o.color))
                vals.add(("shape", o.shape))
                vals.add(("material", o.material))
        if not ({("color", c) for c in TOY_COLORS} <= vals
                and {("shape", s) for s in TOY_SHAPES} <= vals
                and {("material", m) for m in TOY_MATERIALS} <= vals):
            rung_values_ok = False
    rungs_share_dev = all(set(rung.get("eval_scene_ids", [])) == dev_scene_ids and
                          set(rung.get("eval_question_ids", [])) == dev_question_ids for rung in rung_defs)
    rungs_only_train = all(set(rung.get("scene_ids", [])) <= set(train_ids) and
                           set(rung.get("question_ids", [])) <= set(tr_manifest.get("question_ids", []))
                           for rung in rung_defs)

    # --- feature determinism on a visible scene
    probe = toy_by_id[visible_ids[0]]
    probe_masks = [probe.masks[o.id] for o in probe.objects]
    a1 = extract_image_features(backbone, probe.image, probe_masks, min_coverage=cfg.min_coverage)
    if cfg.backbone == "stub":
        fresh = StubBackbone(patch_size=cfg.patch_size, dim=cfg.backbone_dim, seed=cfg.seed)
        a2 = extract_image_features(fresh, probe.image, probe_masks, min_coverage=cfg.min_coverage)
    else:
        a2 = extract_image_features(backbone, probe.image, probe_masks, min_coverage=cfg.min_coverage)
    features_deterministic = bool(
        np.array_equal(a1.patch_tokens, a2.patch_tokens)
        and all(np.array_equal(x.vector, y.vector) for x, y in zip(a1.objects, a2.objects)))

    # --- parameter accounting for all seven arms at both head sizes
    q_dim = len(question_vocab())
    frozen_backbone_params = (int(frozen_info["n_params"]) if frozen_info is not None
                              else int(3 * cfg.patch_size * cfg.patch_size * cfg.backbone_dim))
    max_rung_scenes = max((int(r["n_scenes"]) for r in rung_defs), default=0)
    kmeans_effective_capacity = min(int(cfg.kmeans_n_clusters), max_rung_scenes * grid_tokens)
    arms_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ARM_NAMES:
        arms_summary[arm] = {}
        for head_size in cfg.head_sizes:
            breakdown = arm_parameter_breakdown(
                arm, head_size, patch_dim=patch_dim, q_dim=q_dim, n_objects=cfg.n_objects,
                frozen_backbone_params=frozen_backbone_params, patch_tokens=grid_tokens,
                effective_tokens=(kmeans_effective_capacity if arm == "kmeans_128" else None),
                kmeans_n_clusters=cfg.kmeans_n_clusters, n_queries=MASK_QUERIES,
                mask_decoder_hidden=cfg.mask_decoder_hidden, mask_decoder_heads=cfg.mask_num_heads)
            entry = dict(breakdown)
            entry.update({
                "params": int(breakdown["total_trainable_params"]),
                "n_tokens": int(breakdown["token_capacity"]),
                "n_tokens_effective_sanity": int(breakdown["token_capacity"]),
                "status": "oracle" if arm == "oracle_attrs" else "trained",
                "executable": True,
            })
            arms_summary[arm][head_size] = entry
    all_seven_arms_accounted = (set(arms_summary) == set(ARM_NAMES) and len(ARM_NAMES) == 7 and
                                all(all(set(arms_summary[arm][h]) >=
                                        {"params", "representation_params", "downstream_head_params",
                                         "frozen_backbone_params", "token_capacity", "status", "executable"}
                                        for h in cfg.head_sizes) for arm in ARM_NAMES))
    capacity_match = (arms_summary["dense_reduced"]["small"]["token_capacity"] ==
                      arms_summary["maskpool_gt"]["small"]["token_capacity"] == int(cfg.n_objects))
    maskpool_pred_four_queries = (build_arm("maskpool_pred", patch_dim=patch_dim, q_dim=q_dim,
                                            n_objects=cfg.n_objects).n_tokens() == MASK_QUERIES == 4)

    # --- fetch rung scenes (nested subsets of the split-plan train split)
    rung_scenes_by_name: Dict[str, List[ToyScene]] = {}
    for rung_def in rung_defs:
        rung_scenes_by_name[rung_def["name"]] = [toy_by_id[sid] for sid in sorted(rung_def["scene_ids"])]

    # --- train and evaluate every arm on every rung
    rung_results: List[Dict[str, Any]] = []
    mask_info_by_rung: Dict[str, Dict[str, Any]] = {}
    kmeans_verified = True
    mask_gt_isolated = True
    seg_quality_separate = True
    for rung_def in rung_defs:
        rung_name = rung_def["name"]
        train_scenes = rung_scenes_by_name[rung_name]
        train_scene_ids = sorted(sc.scene_id for sc in train_scenes)
        train_samples = _samples_for_scenes(train_scenes, data)
        assert set(train_scene_ids) <= set(train_ids)
        assert not (set(train_scene_ids) & dev_ids_set)

        # Four-query mask decoder trained on this rung's training GT masks only;
        # frozen before downstream QA-head training and before dev scoring.
        trained_decoder, mask_info = _train_rung_mask_decoder(train_scenes, data, cfg, rung_name,
                                                             patch_dim=patch_dim)
        mask_info["train_scene_ids"] = train_scene_ids
        mask_info_by_rung[rung_name] = mask_info
        mask_gt_isolated = mask_gt_isolated and (
            mask_info["eval_masks_used"] is False and
            mask_info["n_queries"] == MASK_QUERIES == 4 and
            set(mask_info["train_scene_ids"]).isdisjoint(dev_ids_set))

        # Inductive k-means: fit codebook from rung training patch tokens only.
        codebook, cb_info = _fit_inductive_codebook(train_scene_ids, data, cfg, rung_name)
        cb_before = codebook.copy()
        data_rung: Dict[str, Any] = {}
        for sid in visible_ids:
            patch = data[sid]["patch"]
            feature = assign_to_codebook(patch[None, ...], codebook)[0]
            data_rung[sid] = {**data[sid], "kmeans_feature": feature}
        cb_unchanged = bool(np.array_equal(codebook, cb_before))
        cb_info.update({
            "fit_scene_ids": train_scene_ids,
            "n_fit_scenes": len(train_scene_ids),
            "fit_scene_ids_disjoint_from_eval": set(train_scene_ids).isdisjoint(dev_ids_set),
            "codebook_frozen_before_dev_assignment": True,
            "codebook_unchanged_after_dev_assignment": cb_unchanged,
            "dev_features_influenced_codebook": False,
        })
        kmeans_verified = kmeans_verified and (
            set(cb_info["fit_scene_ids"]) == set(train_scene_ids) and
            not (set(cb_info["fit_scene_ids"]) & dev_ids_set) and cb_unchanged)

        arms_out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        val_split = "dev-in"
        val_samples = _samples_for_scenes(by_split[val_split], data_rung)
        for arm in ARM_NAMES:
            arms_out[arm] = {}
            for head_size in cfg.head_sizes:
                summary = arms_summary[arm][head_size]
                train_info: Optional[Dict[str, Any]] = None
                if arm == "oracle_attrs":
                    model = None
                    status = "oracle"
                else:
                    model, train_info = _train_arm(
                        arm, head_size, train_samples, data_rung, cfg, rung_name,
                        val_samples=val_samples, val_split=val_split, patch_dim=patch_dim,
                        trained_decoder=(trained_decoder if arm == "maskpool_pred" else None))
                    status = "ok"
                    if arm == "maskpool_pred" and model.decoder_frozen_for_downstream is not True:
                        raise RuntimeError("maskpool_pred decoder was not frozen before head training")
                metrics = {name: _split_metrics(
                    arm, model, by_split[name], data_rung, toy_by_id, cfg=cfg,
                    tag=f"{rung_name}:{head_size}", split_name=name,
                    collect_predictions=cfg.collect_predictions)
                    for name in DEV_SPLITS}
                arms_out[arm][head_size] = {
                    "status": status,
                    "params": int(summary["total_trainable_params"]),
                    "representation_params": int(summary["representation_params"]),
                    "downstream_head_params": int(summary["downstream_head_params"]),
                    "frozen_backbone_params": int(summary["frozen_backbone_params"]),
                    "token_capacity": int(summary["token_capacity"]),
                    "executable": True,
                    "training": train_info,
                    "metrics": metrics,
                }

        # Segmentation quality is reported separately from downstream QA accuracy.
        seg_quality: Dict[str, Any] = {}
        for name in DEV_SPLITS:
            seg_quality[name] = _segmentation_quality_for_split(trained_decoder, by_split[name], data)
            if ("accuracy" in seg_quality[name] or "relation_accuracy" in seg_quality[name] or
                    "detection_recall_iou50" not in seg_quality[name] or
                    "mean_matched_iou" not in seg_quality[name]):
                seg_quality_separate = False

        # Explicit GT-isolation probe: dev samples collated for maskpool_pred contain only q and patch.
        dev_samples = _samples_for_scenes(by_split["dev-in"], data_rung) if by_split["dev-in"] else []
        if dev_samples:
            probe_batch = _collate("maskpool_pred", dev_samples[:1], data_rung)
            if set(probe_batch) != {"q", "patch"}:
                mask_gt_isolated = False

        rung_results.append({
            "name": rung_name,
            "train_fraction": float(rung_def["train_fraction"]),
            "unit": rung_def.get("unit"),
            "train_group_ids": list(rung_def["group_ids"]),
            "train_scene_ids": train_scene_ids,
            "train_question_ids": list(rung_def["question_ids"]),
            "n_train_groups": int(rung_def["n_groups"]),
            "n_train_scenes": int(len(train_scene_ids)),
            "n_train_questions": int(len(train_samples)),
            "train_scene_ids_sha256": sha256_obj(train_scene_ids),
            "eval_scene_ids": list(rung_def["eval_scene_ids"]),
            "eval_question_ids": list(rung_def["eval_question_ids"]),
            "kmeans_codebook": cb_info,
            "mask_decoder_training": mask_info,
            "segmentation_quality": seg_quality,
            "arms": arms_out,
        })

    # --- diagnostic transductive k-means (excluded from primary inductive comparisons)
    diag_rungs: List[Dict[str, Any]] = []
    diag_arm = DIAGNOSTIC_ARM_NAMES[0]
    if cfg.include_transductive_diagnostic:
        diag_val_samples = _samples_for_scenes(by_split["dev-in"], data)
        for rung_def in rung_defs:
            rung_name = rung_def["name"]
            train_scenes = rung_scenes_by_name[rung_name]
            train_samples = _samples_for_scenes(train_scenes, data)
            diag_entry: Dict[str, Any] = {}
            for head_size in cfg.head_sizes:
                model, train_info = _train_arm(
                    diag_arm, head_size, train_samples, data, cfg, rung_name,
                    val_samples=diag_val_samples, val_split="dev-in", patch_dim=patch_dim)
                metrics = {name: _split_metrics(
                    diag_arm, model, by_split[name], data, toy_by_id, cfg=cfg,
                    tag=f"{rung_name}:{head_size}:diag", split_name=name)
                    for name in DEV_SPLITS}
                diag_entry[head_size] = {
                    "status": "diagnostic_only",
                    "params": int(arm_parameter_breakdown(
                        diag_arm, head_size, patch_dim=patch_dim, q_dim=q_dim, n_objects=cfg.n_objects,
                        frozen_backbone_params=frozen_backbone_params, patch_tokens=grid_tokens,
                        kmeans_n_clusters=cfg.kmeans_n_clusters)["total_trainable_params"]),
                    "training": train_info,
                    "metrics": metrics,
                }
            diag_rungs.append({
                "name": rung_name,
                "train_fraction": float(rung_def["train_fraction"]),
                "train_scene_ids": sorted(sc.scene_id for sc in train_scenes),
                "arms": diag_entry,
            })
    diagnostics = {
        "kmeans_128_transductive": {
            "primary_comparison": False,
            "excluded_from_primary_inductive_comparisons": True,
            "note": ("per-scene k-means clustering of each scene's own patch tokens; transductive "
                     "diagnostic only, never part of primary inductive baseline comparisons"),
            "skipped": not bool(cfg.include_transductive_diagnostic),
            "rungs": diag_rungs,
        }
    }
    kmeans_transductive_excluded = (diag_arm not in ARM_NAMES and
                                    all(diag_arm not in rung["arms"] for rung in rung_results) and
                                    diagnostics[diag_arm]["primary_comparison"] is False)

    oracle_metrics = rung_results[0]["arms"]["oracle_attrs"]["small"]["metrics"]["dev-in"]
    oracle_acc = None if oracle_metrics is None else oracle_metrics["accuracy"]
    oracle_split_accs = []
    for rung in rung_results:
        for hs in cfg.head_sizes:
            for split in DEV_SPLITS:
                m = rung["arms"]["oracle_attrs"][hs]["metrics"].get(split)
                if m is not None:
                    oracle_split_accs.append(float(m["accuracy"]))
    oracle_all_splits_1 = bool(oracle_split_accs) and all(a == 1.0 for a in oracle_split_accs)
    oracle_ok = (oracle_acc is not None and float(oracle_acc) >= float(cfg.oracle_min_acceptance)
                 and oracle_all_splits_1)
    prior_metrics = rung_results[0]["arms"]["prior_only"]["small"]["metrics"]["dev-in"]
    prior_acc = None if prior_metrics is None else prior_metrics["accuracy"]
    maskpool_pred_executable = all(
        rung["arms"]["maskpool_pred"][h]["status"] == "ok" and
        rung["arms"]["maskpool_pred"][h]["params"] > 0 and
        rung["arms"]["maskpool_pred"][h]["token_capacity"] == 4
        for rung in rung_results for h in cfg.head_sizes)
    parameter_accounting_complete = all(
        arms_summary[arm][h]["total_trainable_params"] ==
        arms_summary[arm][h]["representation_params"] + arms_summary[arm][h]["downstream_head_params"]
        for arm in ARM_NAMES for h in cfg.head_sizes) and all(
        arms_summary[arm][h]["downstream_head_params"] ==
        arms_summary["maskpool_gt"][h]["downstream_head_params"]
        for arm in ("dense_xattn", "dense_reduced", "kmeans_128", "maskpool_gt", "maskpool_pred")
        for h in cfg.head_sizes)

    sanity: Dict[str, Any] = {
        "ok": False,
        "split_plan_valid": len(issues) == 0,
        "split_issues": issues,
        "required_splits_present": required_splits_present,
        "all_dev_splits_present": all_splits_present,
        "eval_split_scene_ids_disjoint": bool(eval_scene_ids_disjoint),
        "eval_split_groups_disjoint": bool(eval_groups_disjoint),
        "manifest_valid": bool(manifest_valid),
        "manifest_issues": manifest_problems,
        "manifest_complete_all_scenes_accounted": bool(manifest_complete),
        "manifest_training_is_plan_train": bool(manifest_training_is_plan_train),
        "manifest_no_external_training_scenes": bool(manifest_no_external),
        "manifest_identities_complete": bool(manifest_identities_complete),
        "rungs_nested": bool(rungs_allowed_nested),
        "rungs_combination_allowed_match": bool(rungs_combination_allowed),
        "rungs_allowed_sets_strictly_nested": bool(rungs_allowed_nested),
        "rungs_equal_scene_and_question_counts": bool(rungs_equal_counts),
        "rungs_attribute_coverage": bool(rung_values_ok),
        "rungs_only_rung_combinations": bool(rung_combos_ok),
        "oracle_eq_1_on_every_split": bool(oracle_all_splits_1),
        "rungs_share_development_scenes_and_questions": bool(rungs_share_dev),
        "rungs_use_only_training_scenes": bool(rungs_only_train),
        "held_out_absent_from_train": bool(held_out_absent_from_train),
        "held_out_relations_absent_from_train": bool(held_out_relations_absent_from_train),
        "held_out_instances_absent_from_train": bool(held_out_instances_absent_from_train),
        "held_out_objects_absent_from_dev_familiar": bool(held_out_objects_absent_from_dev_familiar),
        "held_out_relations_absent_from_dev_familiar": bool(held_out_relations_absent_from_dev_familiar),
        "held_out_instances_absent_from_dev_in": bool(held_out_instances_absent_from_dev_in),
        "train_eval_scene_ids_disjoint": bool(train_eval_disjoint),
        "train_eval_groups_disjoint": bool(groups_disjoint),
        "toy_reserved_holdout_hash_unchanged": bool(reserved_hash_unchanged),
        "toy_reserved_holdout_untouched": bool(reserved_untouched),
        "toy_reserved_holdout_error": reserved_error,
        "toy_reserved_holdout_contents_inspected": bool(reserved_contents_inspected),
        "features_deterministic": bool(features_deterministic),
        "all_seven_arms_accounted": bool(all_seven_arms_accounted),
        "capacity_dense_reduced_eq_maskpool_gt": bool(capacity_match),
        "maskpool_pred_executable": bool(maskpool_pred_executable),
        "maskpool_pred_four_queries": bool(maskpool_pred_four_queries),
        "maskpool_pred_eval_gt_isolated": bool(mask_gt_isolated),
        "kmeans_inductive_fit_on_train_only": bool(kmeans_verified),
        "kmeans_transductive_excluded_from_primary": bool(kmeans_transductive_excluded),
        "parameter_accounting_complete": bool(parameter_accounting_complete),
        "segmentation_quality_reported_separately": bool(seg_quality_separate),
        "oracle_min_acceptance": float(cfg.oracle_min_acceptance),
        "oracle_dev_in_accuracy": oracle_acc,
        "oracle_is_analytic_upper_bound": True,
        "oracle_ok": bool(oracle_ok),
    }
    learns, majority = every_rung_learns(
        rung_results, [a for sc in by_split["dev-in"] for _, a in generate_questions(sc)])
    sanity["dev_in_majority_rate"] = majority
    if cfg.backbone == "dinov2":          # the stub backbone carries no image information
        sanity["a_learned_image_arm_beats_majority"] = learns
    non_true_flags = {"ok", "toy_reserved_holdout_contents_inspected"}
    failed = [k for k, v in sanity.items()
              if isinstance(v, bool) and not v and k not in non_true_flags]
    sanity["ok"] = not failed

    # --- explicit accounting for every partition (toy_reserved_holdout: IDs only, never inspected)
    partitions: Dict[str, Dict[str, Any]] = {}
    train_part = _partition_content(train_scenes_full)
    train_part.update({"used_for_arm_training": True, "evaluated": False})
    partitions["train"] = train_part
    for name in DEV_SPLITS:
        part = _partition_content(by_split[name])
        part.update({"evaluated": True, "used_for_arm_training": False})
        partitions[name] = part
    unused_part = _partition_content(unused_scenes)
    unused_part.update({"evaluated": False, "used_for_arm_training": False})
    partitions["unused"] = unused_part
    partitions["toy_reserved_holdout"] = {
        "partition": "toy_reserved_holdout",
        "n_scene_ids_reserved": int(len(reserved_ids)),
        "contents_inspected": False,
        "evaluated": False,
        "used_for_arm_training": False,
    }
    for rung in rung_results:
        scenes = rung_scenes_by_name[rung["name"]]
        part = _partition_content(scenes)
        part.update({
            "train_fraction": float(rung["train_fraction"]),
            "used_for_arm_training": True,
            "evaluated": False,
            "scene_ids_sha256": sha256_obj(sorted(sc.scene_id for sc in scenes)),
        })
        partitions[rung["name"]] = part

    dev_evaluated_scenes = sum(len(by_split[name]) for name in DEV_SPLITS)
    train_questions_total = int(tr_manifest["n_questions"])
    scene_accounting: Dict[str, Any] = {
        "definition": ("A scene record is one view; n_views equals n_scenes. n_object_instances counts unique "
                       "(group_id, object_id) base objects in the partition; n_object_observations counts object "
                       "entries across scene views. The split-plan train split is the complete training corpus; "
                       "rungs are nested group subsets of it. toy_reserved_holdout contents are never inspected; "
                       "only reserved IDs and their hash are counted."),
        "partitions": partitions,
        "eval_pool": {
            "n_eval_groups_generated": int(cfg.n_eval_groups_per_split),
            "n_scenes": int(len(eval_scenes)),
            "inspected_scene_records": int(len(train_ids) + dev_evaluated_scenes + len(unused_ids)),
            "inspected_groups": int(len({toy_by_id[s].group_id for s in visible_ids} |
                                       {sc.group_id for sc in unused_scenes})),
            "inspected_questions": int(train_questions_total + manifest["development"]["n_questions"] +
                                       unused_part["n_questions"]),
            "dev_evaluated_scene_records": int(dev_evaluated_scenes),
            "train_scene_records_used_for_arm_training": int(len(train_scenes_full)),
            "toy_reserved_holdout_reserved_scene_ids": int(len(reserved_ids)),
            "toy_reserved_holdout_contents_inspected": False,
            "unused_scenes": int(len(unused_scenes)),
            "n_scenes_accounted": int(len(eval_scenes)),
        },
        "rung_training": {
            "n_rungs": int(len(rung_results)),
            "n_scenes_total_across_rungs": int(sum(r["n_train_scenes"] for r in rung_results)),
            "n_groups_total_across_rungs": int(sum(r["n_train_groups"] for r in rung_results)),
            "n_questions_total_across_rungs": int(sum(r["n_train_questions"] for r in rung_results)),
            "used_only_for_arm_training": True,
            "subset_of_split_plan_train": True,
        },
        "totals": {
            "n_generated_scene_records": int(len(eval_scenes)),
            "eval_pool_scene_records": int(len(eval_scenes)),
            "train_scene_records": int(len(train_scenes_full)),
            "dev_evaluated_scene_records": int(dev_evaluated_scenes),
            "unused_scene_records": int(len(unused_scenes)),
            "toy_reserved_holdout_scene_ids": int(len(reserved_ids)),
        },
    }
    capacity_report: Dict[str, Any] = {
        "backbone_patch_tokens_sanity": int(grid_tokens),
        "backbone_placeholder": "StubBackbone fixed projection (not a visual model)",
        "frozen_backbone_params_sanity": int(frozen_backbone_params),
        "kmeans_requested_clusters": int(cfg.kmeans_n_clusters),
        "kmeans_effective_codebook_sizes": sorted({int(r["kmeans_codebook"]["k_effective"]) for r in rung_results}),
        "dense_reduced_tokens": int(arms_summary["dense_reduced"]["small"]["token_capacity"]),
        "maskpool_gt_tokens": int(arms_summary["maskpool_gt"]["small"]["token_capacity"]),
        "maskpool_pred_queries": int(MASK_QUERIES),
        "matched_pair": "dense_reduced vs maskpool_gt (same token budget and identical common head parameters)",
        "unavoidable_differences": ("representation parameters differ across arms; maskpool_pred additionally "
                                    "contains the four-query mask decoder; kmeans_128 token capacity is capped by "
                                    "training token count when K=128 exceeds available tokens"),
    }

    split_sizes: Dict[str, int] = {
        "train": int(len(train_ids)),
        **{name: int(len(plan.splits.get(name, ()))) for name in DEV_SPLITS},
        "unused": int(len(unused_ids)),
        "toy_reserved_holdout": int(len(reserved_ids)),
    }
    payload: Dict[str, Any] = {
        "harness": HARNESS_VERSION,
        "status": "WP12B_SANITY",
        "scope": "sanity",
        "counts_as_evidence": False,
        "threshold": None,
        "gate_status": "BLOCKED",
        "notes": [
            "generated toy data only: this is a WP12b mechanics/sanity run, not evidence about any real dataset or representation",
            "no threshold is frozen and the G12 gate verdict stays BLOCKED; nothing here is a pilot or confirmatory result",
            "the split-plan train split is the complete training corpus; 80/40/20 rungs are deterministic nested base-group subsets of it",
            "development scenes and questions are identical across all rungs; the synthetic reserved partition is toy_reserved_holdout (hash/isolation only, never inspected)",
            "kmeans_128 is inductive: its codebook is fitted from training patch tokens only, frozen, then development features are assigned to frozen centroids; kmeans_128_transductive is diagnostic only",
            "maskpool_pred uses a four-query object-mask decoder trained on training-scene ground-truth masks only (Hungarian BCE+Dice), frozen before downstream head training; it never receives evaluation masks and is not integrated into RHAN production",
            "segmentation quality is reported separately from downstream relational-reasoning accuracy",
            "the DINOv2 path was not executed on real weights in this run; StubBackbone is a fixed random projection, not a visual model; DINOv2 frozen parameter accounting is supplied for the owner Kaggle runner",
            "oracle_attrs is an analytic upper-bound diagnostic; oracle_min_acceptance=1.0 is a minimum sanity floor, not a ceiling",
            "maskpool_gt uses ground-truth toy masks as an oracle ablation only",
        ],
        "seed": int(cfg.seed),
        "config": asdict(cfg),
        "config_hash": cfg.config_hash(),
        "source_hashes": _source_hashes(),
        "n_eval_groups_per_split": int(cfg.n_eval_groups_per_split),
        "n_eval_groups_per_rung_train": int(cfg.n_train_groups_per_rung),
        "n_eval_scenes": int(len(eval_scenes)),
        "n_eval_dev_scenes": int(dev_evaluated_scenes),
        "n_train_scenes_total": int(len(train_scenes_full)),
        "n_train_groups_total": int(tr_manifest["n_groups"]),
        "n_rung_train_scenes_total": int(sum(r["n_train_scenes"] for r in rung_results)),
        "rung_train_scene_ids_hash": sha256_obj(sorted({sid for r in rung_results for sid in r["train_scene_ids"]})),
        "split_sizes": split_sizes,
        "scene_accounting": scene_accounting,
        "capacity_report": capacity_report,
        "held_out_combinations": [list(t) for t in held],
        "held_out_combinations_hash": plan.held_out_combinations_hash,
        "held_out_relations": [[list(a), p, list(b)] for a, p, b in held_rel],
        "held_out_relations_hash": plan.held_out_relations_hash,
        "instance_holdout": list(instance_holdout),
        "split_manifest_hash": plan.split_manifest_hash,
        "combination_ladder_hash": ladder.hash,
        "toy_reserved_holdout_hash": manifest["toy_reserved_holdout"]["hash"],
        "toy_reserved_holdout": manifest["toy_reserved_holdout"],
        "experiment_manifest": manifest,
        "manifest_hash": manifest["manifest_hash"],
        "sanity": sanity,
        "headline": {
            "oracle_dev_in_accuracy": oracle_acc,
            "oracle_min_acceptance": float(cfg.oracle_min_acceptance),
            "prior_only_dev_in_accuracy": prior_acc,
        },
        "arms_summary": arms_summary,
        "arms": arms_summary,
        "parameter_accounting": arms_summary,
        "diagnostics": diagnostics,
        "rungs": rung_results,
    }
    return payload


def render_toy_summary(payload: Dict[str, Any]) -> str:
    sanity = payload["sanity"]
    account = payload["scene_accounting"]
    lines = [
        f"G12 toy sanity (WP12b; scope=sanity, counts_as_evidence=False) {'SANITY OK' if sanity['ok'] else 'SANITY FAILED'}",
        f"seed={payload['seed']}  config_hash={payload['config_hash'][:16]}  manifest_hash={payload['manifest_hash'][:16]}",
        f"eval pool (generated): groups={payload['n_eval_groups_per_split']} scene_views={payload['n_eval_scenes']}  "
        f"training corpus (split-plan train)={payload['n_train_scenes_total']}  "
        f"dev evaluated={payload['n_eval_dev_scenes']}  "
        f"toy_reserved_holdout={payload['split_sizes']['toy_reserved_holdout']} (opaque)",
        f"splits: {payload['split_sizes']}",
        f"rungs: {[(r['name'], r['n_train_groups'], r['n_train_scenes'], r['n_train_questions']) for r in payload['rungs']]}",
        f"held-out combinations: {len(payload['held_out_combinations'])}  hash: {payload['held_out_combinations_hash'][:16]}",
        f"toy_reserved_holdout_hash: {payload['toy_reserved_holdout_hash'][:16]}",
        f"oracle dev-in: {sanity['oracle_dev_in_accuracy']} (analytic upper bound; minimum acceptance "
        f"{sanity['oracle_min_acceptance']})  prior-only dev-in: {payload['headline']['prior_only_dev_in_accuracy']}",
    ]
    failed = [k for k, v in sanity.items()
              if isinstance(v, bool) and not v and k not in ("ok", "toy_reserved_holdout_contents_inspected")]
    if failed:
        lines.append("failed checks: " + ", ".join(sorted(failed)))
    for arm in ARM_NAMES:
        by_head = payload["arms_summary"][arm]
        small = by_head["small"]
        large = by_head["large"]
        lines.append(
            f"  arm {arm}: small params={small['params']} (repr={small['representation_params']}, "
            f"head={small['downstream_head_params']}, frozen_backbone={small['frozen_backbone_params']}, "
            f"tokens={small['token_capacity']}) status={small['status']}; large params={large['params']}")
    diag = payload["diagnostics"]["kmeans_128_transductive"]
    lines.append(f"  diagnostic kmeans_128_transductive: primary_comparison={diag['primary_comparison']} "
                 f"(excluded from primary inductive comparisons)")
    lines.append("note: generated toy data only; no threshold, G12 stays BLOCKED, not evidence.")
    return "\n".join(lines)
