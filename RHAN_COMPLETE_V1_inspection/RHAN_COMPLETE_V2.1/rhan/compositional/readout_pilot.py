"""G12 toy pilot, version 3: one shared read-out, many token sets (dev scope; never evidence).

Every arm answers the same ordered question with the same small transformer. Only the set of
(feature, position) tokens it reads differs, so a difference between arms is a difference between
representations. Training scenes are streamed to disk, so their number is not limited by RAM.
Dev splits, held-out combinations and the sealed holdout come from ``build_pilot_corpus``; the
sealed scenes are never encoded.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.hashing import sha256_file, sha256_obj
from ..core.seed import derive_seed
from .baselines import fit_kmeans_codebook
from .corpus import build_pilot_corpus
from .generator import (RELATION_TOKENS, TOY_COLORS, TOY_MATERIALS, TOY_SHAPES, answer_question,
                        generate_questions, generate_toy_scenes)
from .image_features import FrozenDinoV2Backbone, StubBackbone, _mask_patch_fractions, extract_batch
from .mask_decoder import (ObjectMaskDecoder, decode_predicted_masks, pool_predicted_objects,
                           segmentation_quality_from_predictions, train_mask_decoder)
from .splits import scene_relation_combos

HARNESS = "g12-toy-readout/7"
DEV_SPLITS = ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance")
ARMS = ("prior_only", "oracle_tokens", "dense_xattn", "dense_reduced", "kmeans_128", "maskpool_gt",
        "maskpool_pred")
IMAGE_ARMS = ARMS[2:]
WORDS = ("attribute", "relation", "is", "the", *TOY_COLORS, *TOY_SHAPES, *TOY_MATERIALS, *RELATION_TOKENS, "position")
WORD_ID = {w: i + 1 for i, w in enumerate(WORDS)}          # 0 = padding
MAX_WORDS = 9
ORACLE_DIM = len(TOY_COLORS) + len(TOY_SHAPES) + len(TOY_MATERIALS)


@dataclass
class ReadoutPilotConfig:
    seed: int = 7
    train_scenes_per_rung: int = 10000
    val_scenes: int = 500                 # same distribution as training; used only to pick the best step
    eval_groups_per_split: int = 200
    train_fractions: Tuple[float, ...] = (0.8, 0.4, 0.2)
    image_size: int = 224
    n_objects: int = 4
    questions_per_scene: int = 96         # upper bound; 16 per scene let the model memorise relations
    backbone: str = "stub"
    weights_file: str = ""
    weights_sha256: str = ""
    backbone_dim: int = 64                # stub only
    device: str = "cpu"
    extract_batch_size: int = 64
    chunk_scenes: int = 512
    position_questions: int = 8          # training only: where ONE object is, from the image centre; never scored
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    steps: int = 12000
    batch_size: int = 512
    lr: float = 6e-4                      # peak of a one-cycle schedule
    weight_decay: float = 0.05
    eval_every: int = 500
    decoder_scenes: int = 2000
    decoder_steps: int = 1500
    codebook_tokens: int = 100000
    kmeans_clusters: int = 128
    bootstrap: int = 1000
    pair_materials: int = 1               # 1: every trained colour-shape pair appears in both materials
    relation_warmup: float = 0.0          # fraction of steps with no relation questions
    lr_schedule: str = "onecycle"         # or "flat": 10% warmup, hold to 70%, cosine to zero
    rungs: str = ""                       # e.g. "80" runs only rung-80; empty runs all
    work_dir: str = ""                    # feature files (deleted afterwards)


def encode_ordered(text: str) -> np.ndarray:
    """Word ids in order, padded. Unknown words are an error, never silently dropped."""
    words = text.lower().split()
    if len(words) > MAX_WORDS:
        raise ValueError(f"question too long: {text!r}")
    out = np.zeros(MAX_WORDS, dtype=np.int64)
    out[: len(words)] = [WORD_ID[w] for w in words]
    return out


def position_questions(scene: Any) -> List[Tuple[str, int]]:
    """Is a uniquely named object left or right of, above or below, the image centre?"""
    names = [(o.color, o.shape) for o in scene.objects]
    out = []
    for o in scene.objects:
        if names.count((o.color, o.shape)) != 1:
            continue
        for p, holds in zip(RELATION_TOKENS, (o.x < 0, o.x > 0, o.y > 0, o.y < 0)):
            out.append((f"position is the {o.color} {o.shape} {p}", int(holds)))
    return out


def sample_questions(scene: Any, n: int, seed: int, held_relations: set,
                     positions: int = 0) -> List[Tuple[str, int]]:
    """Up to n distinct training questions, half attribute and half relation; held compositions excluded.

    ``positions`` adds up to that many single-object position questions. They are training practice
    only: the dev splits never contain them, and every arm receives the same ones.
    """
    rng = np.random.default_rng(int(derive_seed("g12-v3-questions", seed, scene.scene_id)))
    objs = list(scene.objects)
    attr = [f"attribute is the {o.color} {o.shape} {m}" for o in objs for m in TOY_MATERIALS]
    rel = []
    for a in objs:
        for b in objs:
            if a.id == b.id:
                continue
            for p in RELATION_TOKENS:
                if (a.attribute_triple(), p, b.attribute_triple()) in held_relations:
                    continue
                rel.append(f"relation is the {a.color} {a.shape} {p} the {b.color} {b.shape}")
    out: List[Tuple[str, int]] = []
    for pool, want in ((attr, n // 2), (rel, n - n // 2)):
        taken = 0
        for i in rng.permutation(len(pool)):
            if taken >= want:
                break
            try:
                out.append((pool[i], int(answer_question(scene, pool[i]))))
                taken += 1
            except ValueError:            # colour+shape names two objects
                continue
    if positions:
        pool = position_questions(scene)
        out += [pool[i] for i in rng.permutation(len(pool))[:positions]]
    return out


def train_scene_stream(cfg: ReadoutPilotConfig, allowed: Sequence[Any], held_relations: set, n: int,
                       tag: str):
    """Yield chunks of training scenes restricted to ``allowed`` combinations and no held relation."""
    made, part = 0, 0
    while made < n:
        scenes = generate_toy_scenes(cfg.chunk_scenes, allowed_combinations=list(allowed),
                                     seed=int(derive_seed("g12-v3", cfg.seed, tag, part)) % (2 ** 31),
                                     image_size=cfg.image_size, views_per_scene=1,
                                     n_objects_range=(cfg.n_objects, cfg.n_objects), instance_prefix="tr")
        part += 1
        keep = [s for s in scenes if not (set(scene_relation_combos(s.to_fixture_scene())) & held_relations)]
        keep = keep[: n - made]
        made += len(keep)
        if part > 4 * (n // cfg.chunk_scenes + 2):
            raise RuntimeError("could not generate enough training scenes without held relations")
        yield keep


def seen_scenes(scenes: Sequence[Any], allowed: Any) -> List[Any]:
    """Scenes whose objects are all combinations this rung trained on."""
    allowed = set(allowed)
    return [s for s in scenes if all(o.attribute_triple() in allowed for o in s.objects)]


class SceneSet:
    """Per-scene arrays for one set of scenes; patch tokens live in a memory-mapped file."""

    def __init__(self, path: Path, n: int, n_patches: int, dim: int, n_objects: int):
        self.path = path
        self.patch = np.memmap(path, dtype=np.float16, mode="w+", shape=(n, n_patches, dim))
        self.gt = np.zeros((n, n_objects, n_patches), dtype=np.float16)
        self.attr = np.zeros((n, n_objects, ORACLE_DIM), dtype=np.float32)
        self.pos = np.zeros((n, n_objects, 2), dtype=np.float32)
        self.q: List[np.ndarray] = []
        self.y: List[float] = []
        self.owner: List[int] = []
        self.kind: List[int] = []         # 0 attribute, 1 relation
        self.size = 0

    def add(self, scenes: Sequence[Any], backbone: Any, questions: Callable[[Any], List[Tuple[str, int]]]) -> None:
        for start in range(0, len(scenes), 64):
            batch = scenes[start:start + 64]
            results = extract_batch(backbone, [s.image for s in batch],
                                    [[s.masks[o.id] for o in s.objects] for s in batch], min_coverage=0.5)
            for s, res in zip(batch, results):
                i = self.size
                self.patch[i] = res.patch_tokens
                gh, gw = res.grid
                for j, o in enumerate(s.objects):
                    self.gt[i, j] = _mask_patch_fractions(s.masks[o.id], gh, gw).reshape(-1)
                    self.attr[i, j, TOY_COLORS.index(o.color)] = 1
                    self.attr[i, j, len(TOY_COLORS) + TOY_SHAPES.index(o.shape)] = 1
                    self.attr[i, j, len(TOY_COLORS) + len(TOY_SHAPES) + TOY_MATERIALS.index(o.material)] = 1
                    self.pos[i, j] = ((o.x + 1) / 2, (1 - o.y) / 2)
                for text, answer in questions(s):
                    self.q.append(encode_ordered(text))
                    self.y.append(float(answer))
                    self.owner.append(i)
                    self.kind.append({"attribute": 0, "relation": 1, "position": 2}[text.split()[0]])
                self.size += 1

    def freeze(self) -> None:
        self.q_t = torch.from_numpy(np.stack(self.q))
        self.y_t = torch.tensor(self.y, dtype=torch.float32)
        self.owner_t = torch.tensor(self.owner, dtype=torch.long)
        self.kind_np = np.asarray(self.kind)


def grid_positions(n_patches: int) -> torch.Tensor:
    g = int(round(n_patches ** 0.5))
    yy, xx = np.mgrid[0:g, 0:g]
    return torch.tensor(np.stack([(xx.ravel() + 0.5) / g, (yy.ravel() + 0.5) / g], 1), dtype=torch.float32)


class Readout(nn.Module):
    """Question words and a token set are encoded together; the first output answers yes or no."""

    def __init__(self, feature_dim: int, cfg: ReadoutPilotConfig, compress: int = 0,
                 normalise: bool = True):
        super().__init__()
        d = cfg.d_model
        self.word = nn.Embedding(len(WORDS) + 1, d, padding_idx=0)
        self.word_pos = nn.Parameter(torch.randn(MAX_WORDS + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.feature = nn.Sequential(nn.LayerNorm(feature_dim) if normalise else nn.Identity(),
                                     nn.Linear(feature_dim, d))
        # One frequency on centred positions. Six frequencies, or uncentred positions, never learned relations.
        self.place = nn.Linear(2 * 3, d)
        self.compress = None
        if compress:
            self.latents = nn.Parameter(torch.randn(compress, d) * 0.02)
            self.compress = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, q: torch.Tensor, feats: Optional[torch.Tensor], xy: Optional[torch.Tensor],
                valid: Optional[torch.Tensor]) -> torch.Tensor:
        b = q.shape[0]
        x = torch.cat([self.cls.expand(b, 1, -1), self.word(q)], 1) + self.word_pos
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=q.device), q == 0], 1)
        if feats is not None:
            c = (2.0 * xy - 1.0)[..., None]
            place = torch.cat([(np.pi * c).sin(), (np.pi * c).cos(), c], -1).flatten(-2)
            tokens = self.feature(feats) + self.place(place)
            if self.compress is not None:
                latents = self.latents.expand(b, -1, -1)
                tokens = self.compress(latents, tokens, tokens,
                                       key_padding_mask=None if valid is None else ~valid)[0]
                valid = None
            x = torch.cat([x, tokens], 1)
            tpad = (torch.zeros(b, tokens.shape[1], dtype=torch.bool, device=q.device)
                    if valid is None else ~valid)
            pad = torch.cat([pad, tpad], 1)
        return self.out(self.encoder(x, src_key_padding_mask=pad)[:, 0]).squeeze(-1)


Tokens = Callable[[np.ndarray], Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]


def draw_batch(rng: np.random.Generator, kinds: np.ndarray, batch: int, step: int, steps: int,
               relation_warmup: float) -> np.ndarray:
    """Question indices for one step; relation questions (kind 1) are withheld during the warmup."""
    if step <= relation_warmup * steps:
        pool = np.flatnonzero(kinds != 1)
        return np.sort(pool[rng.integers(0, len(pool), batch)])
    return np.sort(rng.integers(0, len(kinds), batch))


def flat_schedule(steps: int) -> Callable[[int], float]:
    up, down = max(1, steps // 10), max(1, int(steps * 0.7))

    def factor(step: int) -> float:
        if step < up:
            return (step + 1) / (up + 1)
        if step <= down:
            return 1.0
        return 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, (step - down) / max(1, steps - down)))))
    return factor


def train_readout(model: Readout, train: SceneSet, val: SceneSet, train_tokens: Tokens, val_tokens: Tokens,
                  cfg: ReadoutPilotConfig, seed: int) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.lr_schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, flat_schedule(cfg.steps))
    best, best_state, best_step, history = float("inf"), None, 0, []
    for step in range(1, cfg.steps + 1):
        idx = draw_batch(rng, train.kind_np, cfg.batch_size, step, cfg.steps, cfg.relation_warmup)
        ti = torch.from_numpy(idx)
        logits = model(train.q_t[ti].to(cfg.device), *train_tokens(train.owner_t[ti].numpy()))
        loss = F.binary_cross_entropy_with_logits(logits, train.y_t[ti].to(cfg.device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            logit = predict(model, val, val_tokens, cfg)
            vl = float(F.binary_cross_entropy_with_logits(logit, val.y_t))
            history.append({"step": step, "val_bce": vl, "train_bce": float(loss.detach())})
            if vl < best and step > cfg.relation_warmup * cfg.steps:
                best, best_step = vl, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("training diverged: validation loss was never finite")
    model.load_state_dict(best_state)
    return {"best_step": best_step, "best_val_bce": best, "history": history}


@torch.no_grad()
def predict(model: Readout, data: SceneSet, tokens: Tokens, cfg: ReadoutPilotConfig) -> torch.Tensor:
    model.eval()
    out = []
    for s in range(0, len(data.y), cfg.batch_size):
        ti = torch.arange(s, min(s + cfg.batch_size, len(data.y)))
        out.append(model(data.q_t[ti].to(cfg.device), *tokens(data.owner_t[ti].numpy())).cpu())
    model.train()
    return torch.cat(out)


def accuracy_report(logits: torch.Tensor, data: SceneSet, resamples: int, seed: int) -> Dict[str, Any]:
    """Accuracy overall and per question type, bootstrapped over scenes."""
    correct = ((logits > 0).float() == data.y_t).numpy().astype(np.float64)
    owner = data.owner_t.numpy()
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}
    for name, sel in (("all", np.ones(len(correct), bool)), ("attribute", data.kind_np == 0),
                      ("relation", data.kind_np == 1)):
        hits = np.bincount(owner[sel], weights=correct[sel], minlength=data.size)
        total = np.bincount(owner[sel], minlength=data.size).astype(np.float64)
        picks = rng.integers(0, data.size, (resamples, data.size))
        boot = hits[picks].sum(1) / np.maximum(total[picks].sum(1), 1)
        share = float(data.y_t.numpy()[sel].mean())
        out[name] = {"accuracy": float(correct[sel].mean()), "ci_low": float(np.quantile(boot, 0.025)),
                     "ci_high": float(np.quantile(boot, 0.975)), "majority": max(share, 1 - share),
                     "n_questions": int(sel.sum())}
    return out


# ------------------------------------------------------------------ token sets
def _patch_tokens(data: SceneSet, cfg: ReadoutPilotConfig) -> Tokens:
    xy = grid_positions(data.patch.shape[1]).to(cfg.device)

    def get(owner: np.ndarray):
        feats = torch.from_numpy(np.asarray(data.patch[owner])).to(cfg.device).float()
        return feats, xy.expand(len(owner), -1, -1), None
    return get


def _fixed_tokens(feats: torch.Tensor, xy: torch.Tensor, valid: torch.Tensor, cfg: ReadoutPilotConfig) -> Tokens:
    def get(owner: np.ndarray):
        ti = torch.from_numpy(owner)
        return feats[ti].to(cfg.device).float(), xy[ti].to(cfg.device), valid[ti].to(cfg.device)
    return get


def gt_object_tokens(data: SceneSet, cfg: ReadoutPilotConfig) -> Tokens:
    xy_grid = grid_positions(data.patch.shape[1]).to(cfg.device)
    feats, centres = [], []
    for s in range(0, data.size, 256):
        p = torch.from_numpy(np.asarray(data.patch[s:s + 256])).to(cfg.device).float()
        m = torch.from_numpy(data.gt[s:s + 256]).to(cfg.device).float()
        w = m.sum(-1, keepdim=True).clamp(min=1e-6)
        feats.append((m @ p / w).half().cpu())
        centres.append((m @ xy_grid / w).cpu())
    f, c = torch.cat(feats), torch.cat(centres)
    return _fixed_tokens(f, c, torch.ones(f.shape[:2], dtype=torch.bool), cfg)


def predicted_object_tokens(data: SceneSet, decoder: ObjectMaskDecoder, cfg: ReadoutPilotConfig) -> Tokens:
    """Predicted masks only. A scene with no usable mask gets one global-mean token."""
    xy_grid = grid_positions(data.patch.shape[1])
    q = decoder.n_queries
    feats = torch.zeros(data.size, q, data.patch.shape[2], dtype=torch.float16)
    centres = torch.full((data.size, q, 2), 0.5)
    valid = torch.zeros(data.size, q, dtype=torch.bool)
    decoder.to(cfg.device).eval()
    for s in range(0, data.size, 256):
        p = torch.from_numpy(np.asarray(data.patch[s:s + 256])).to(cfg.device).float()
        with torch.no_grad():
            probs = torch.sigmoid(decoder(p)).cpu()
        p = p.cpu()
        for k in range(len(p)):
            i = s + k
            pooled = pool_predicted_objects(p[k], probs[k], decode_predicted_masks(probs[k]))
            for j in pooled["valid_indices"]:
                feats[i, j] = pooled["features"][j].half()
                centres[i, j] = (probs[k, j] @ xy_grid) / probs[k, j].sum().clamp(min=1e-6)
                valid[i, j] = True
            if not pooled["valid_indices"]:
                feats[i, 0] = p[k].mean(0).half()
                valid[i, 0] = True
    return _fixed_tokens(feats, centres, valid, cfg)


def fit_codebook(train: SceneSet, cfg: ReadoutPilotConfig, seed: int) -> np.ndarray:
    """K-means over a random sample of TRAINING patch tokens only."""
    rng = np.random.default_rng(seed)
    n, p, d = train.patch.shape
    scenes = np.sort(rng.choice(n, min(n, max(1, cfg.codebook_tokens // 32)), replace=False))
    take = min(p, max(1, cfg.codebook_tokens // len(scenes)))
    block = np.empty((len(scenes) * take, d), dtype=np.float32)
    for k, i in enumerate(scenes):
        block[k * take:(k + 1) * take] = train.patch[i, np.sort(rng.choice(p, take, replace=False))]
    return fit_kmeans_codebook(block, n_clusters=cfg.kmeans_clusters, seed=seed)


def kmeans_tokens(data: SceneSet, codebook: np.ndarray, cfg: ReadoutPilotConfig) -> Tokens:
    """One token per codebook entry present in the scene, placed at the mean of its patches."""
    book = torch.from_numpy(codebook).to(cfg.device)
    k = len(codebook)
    xy_grid = grid_positions(data.patch.shape[1]).to(cfg.device)
    present, centres = [], []
    for s in range(0, data.size, 128):
        p = torch.from_numpy(np.asarray(data.patch[s:s + 128])).to(cfg.device).float()
        labels = torch.cdist(p, book.expand(len(p), -1, -1)).argmin(-1)
        onehot = F.one_hot(labels, k).float().transpose(1, 2)
        count = onehot.sum(-1)
        present.append((count > 0).cpu())
        centres.append((onehot @ xy_grid / count.clamp(min=1)[..., None]).cpu())
    valid, xy = torch.cat(present), torch.cat(centres)
    host_book = torch.from_numpy(codebook)

    def get(owner: np.ndarray):
        ti = torch.from_numpy(owner)
        return (host_book.expand(len(owner), -1, -1).to(cfg.device), xy[ti].to(cfg.device),
                valid[ti].to(cfg.device))
    return get


def oracle_tokens(data: SceneSet, cfg: ReadoutPilotConfig) -> Tokens:
    f, c = torch.from_numpy(data.attr), torch.from_numpy(data.pos)
    return _fixed_tokens(f, c, torch.ones(f.shape[:2], dtype=torch.bool), cfg)


# ------------------------------------------------------------------ the run
def health(rungs: Sequence[Dict[str, Any]]) -> Dict[str, Optional[bool]]:
    """A run is usable only if attribute AND relation questions beat the majority answer on dev-in.

    Both controls must do so in every rung. If an image arm does not, its ranking against the other
    arms cannot be read, so that is flagged too. ``None`` means the arm was not run.
    """
    def beats(arm: Dict[str, Any]) -> bool:
        split = arm["metrics"].get("dev-seen", arm["metrics"].get("dev-in"))
        return all(split[kind]["ci_low"] > split[kind]["majority"] for kind in ("attribute", "relation"))

    def check(names: Sequence[str]) -> Optional[bool]:
        ran = [r["arms"][a] for r in rungs for a in names if a in r["arms"]]
        return all(beats(a) for a in ran) if ran else None
    return {"oracle_tokens_learn": check(["oracle_tokens"]), "maskpool_gt_learns": check(["maskpool_gt"]),
            "every_image_arm_learns": check(IMAGE_ARMS)}


def run_readout_pilot(cfg: ReadoutPilotConfig, arms: Sequence[str] = ARMS,
                      out: Optional[str] = None, log: Callable[[str], None] = print) -> Dict[str, Any]:
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    if cfg.lr_schedule not in ("onecycle", "flat"):
        raise ValueError("lr_schedule must be 'onecycle' or 'flat'")
    if not 0.0 <= cfg.relation_warmup < 1.0:
        raise ValueError("relation_warmup must be in [0, 1)")
    wanted = {f"rung-{r.strip()}" for r in cfg.rungs.split(",") if r.strip()}
    names = {f"rung-{int(round(f * 100))}" for f in cfg.train_fractions}
    if wanted - names:
        raise ValueError(f"unknown rungs: {sorted(wanted - names)}")
    if cfg.backbone == "dinov2":
        if not cfg.weights_file or len(cfg.weights_sha256) != 64:
            raise ValueError("DINOv2 needs a local weights_file and its 64-hex sha256")
        backbone: Any = FrozenDinoV2Backbone(image_size=cfg.image_size, weights_file=cfg.weights_file,
                                             weights_sha256=cfg.weights_sha256, device=cfg.device,
                                             batch_size=cfg.extract_batch_size)
    elif cfg.backbone == "phijepa":
        from .phijepa_backbone import FrozenPhiJepaBackbone
        backbone = FrozenPhiJepaBackbone(image_size=cfg.image_size, weights_file=cfg.weights_file,
                                         weights_sha256=cfg.weights_sha256, device=cfg.device,
                                         batch_size=cfg.extract_batch_size)
    elif cfg.backbone == "stub":
        backbone = StubBackbone(patch_size=14, dim=cfg.backbone_dim, seed=cfg.seed)
    else:
        raise ValueError("backbone must be 'stub', 'dinov2' or 'phijepa'")

    corpus = build_pilot_corpus(seed=cfg.seed, train_fractions=tuple(cfg.train_fractions),
                                n_train_groups_per_rung=cfg.eval_groups_per_split,
                                n_eval_groups_per_split=cfg.eval_groups_per_split,
                                image_size=cfg.image_size, views_per_scene=1, n_objects=cfg.n_objects,
                                pair_materials=bool(cfg.pair_materials))
    plan, ladder = corpus.plan, corpus.ladder
    held_rel = set(corpus.held_relations)
    by_id = {s.scene_id: s for s in corpus.scenes}
    sealed = {sid for ids in plan.sealed.values() for sid in ids}
    dev = {name: [by_id[sid] for sid in sorted(plan.splits[name])] for name in DEV_SPLITS}
    if sealed & {s.scene_id for scenes in dev.values() for s in scenes}:
        raise RuntimeError("a sealed scene is in a dev split")

    work = Path(tempfile.mkdtemp(prefix="g12v3-", dir=cfg.work_dir or None))
    started = time.time()
    try:
        probe = extract_batch(backbone, [dev["dev-in"][0].image],
                              [[dev["dev-in"][0].masks[o.id] for o in dev["dev-in"][0].objects]], min_coverage=0.5)[0]
        n_patches, dim = probe.patch_tokens.shape

        def new_set(name: str, n: int) -> SceneSet:
            return SceneSet(work / f"{name}.f16", n, n_patches, dim, cfg.n_objects)

        dev_sets = {}
        for name, scenes in dev.items():
            ds = new_set(name, len(scenes))
            ds.add(scenes, backbone, generate_questions)
            ds.freeze()
            dev_sets[name] = ds

        rungs: List[Dict[str, Any]] = []
        for rung in ladder:
            tag = f"rung-{int(round(rung['train_fraction'] * 100))}"
            if wanted and tag not in wanted:
                continue
            sets = {}
            for part, count in (("train", cfg.train_scenes_per_rung), ("val", cfg.val_scenes)):
                ds = new_set(f"{tag}-{part}", count)
                for chunk in train_scene_stream(cfg, rung["train_allowed"], held_rel, count, f"{tag}-{part}"):
                    ds.add(chunk, backbone,
                           lambda s: sample_questions(s, cfg.questions_per_scene, cfg.seed, held_rel,
                                                      cfg.position_questions))
                ds.freeze()
                sets[part] = ds
                log(f"{tag} {part}: {ds.size} scenes, {len(ds.y)} questions ({time.time() - started:.0f}s)")
            train, val = sets["train"], sets["val"]
            # "dev-in" mixes in combinations a small rung never saw; "dev-seen" is the part it did see.
            seen = seen_scenes(dev["dev-in"], rung["train_allowed"])
            if not seen:
                raise RuntimeError(f"{tag}: no dev-in scene uses only this rung's combinations")
            rung_dev = dict(dev_sets)
            rung_dev["dev-seen"] = new_set(f"{tag}-dev-seen", len(seen))
            rung_dev["dev-seen"].add(seen, backbone, generate_questions)
            rung_dev["dev-seen"].freeze()
            everything = {"train": train, "val": val, **rung_dev}
            result: Dict[str, Any] = {"name": tag, "n_train_scenes": train.size, "n_train_questions": len(train.y),
                                      "arms": {}}
            for arm in arms:
                seed = int(derive_seed("g12-v3-arm", cfg.seed, tag, arm)) % (2 ** 31)
                torch.manual_seed(seed)
                feature_dim, compress, extra = dim, 0, {}
                if arm == "prior_only":
                    feature_dim = 1
                    tokens = {k: (lambda owner: (None, None, None)) for k in everything}
                elif arm == "oracle_tokens":
                    feature_dim = ORACLE_DIM
                    tokens = {k: oracle_tokens(v, cfg) for k, v in everything.items()}
                elif arm in ("dense_xattn", "dense_reduced"):
                    compress = cfg.n_objects if arm == "dense_reduced" else 0
                    tokens = {k: _patch_tokens(v, cfg) for k, v in everything.items()}
                elif arm == "kmeans_128":
                    book = fit_codebook(train, cfg, seed)
                    tokens = {k: kmeans_tokens(v, book, cfg) for k, v in everything.items()}
                elif arm == "maskpool_gt":
                    tokens = {k: gt_object_tokens(v, cfg) for k, v in everything.items()}
                else:
                    n_dec = min(cfg.decoder_scenes, train.size)
                    decoder = ObjectMaskDecoder(dim, hidden=cfg.d_model, num_heads=cfg.heads).to(cfg.device)
                    patches = torch.from_numpy(np.asarray(train.patch[:n_dec])).to(cfg.device).float()
                    masks = [torch.from_numpy((train.gt[i] > 0.5).astype(np.float32)).to(cfg.device)
                             for i in range(n_dec)]
                    info = train_mask_decoder(decoder, patches, masks, steps=cfg.decoder_steps, seed=seed)
                    del patches, masks
                    quality = {}
                    for name, ds in rung_dev.items():
                        take = min(200, ds.size)
                        with torch.no_grad():
                            pr = torch.sigmoid(decoder(torch.from_numpy(np.asarray(ds.patch[:take]))
                                                       .to(cfg.device).float())).cpu()
                        q = [segmentation_quality_from_predictions(pr[i], torch.from_numpy(
                            (ds.gt[i] > 0.5).astype(np.float32))) for i in range(take)]
                        quality[name] = {key: float(np.mean([x[key] for x in q]))
                                         for key in ("mean_matched_iou", "detection_recall_iou50")}
                    extra = {"segmentation_quality": quality, "decoder_loss_final": info["loss_final"]}
                    tokens = {k: predicted_object_tokens(v, decoder, cfg) for k, v in everything.items()}
                    del decoder
                # the oracle input is a multi-hot code, not an image feature: normalising it slowed learning
                model = Readout(feature_dim, cfg, compress=compress, normalise=arm != "oracle_tokens")
                training = train_readout(model, train, val, tokens["train"], tokens["val"], cfg, seed)
                metrics = {name: accuracy_report(predict(model, ds, tokens[name], cfg), ds, cfg.bootstrap, seed)
                           for name, ds in rung_dev.items()}
                result["arms"][arm] = {"metrics": metrics, "training": training,
                                       "trainable_params": sum(p.numel() for p in model.parameters()), **extra}
                log(f"{tag} {arm}: " + " ".join(
                    f"{n[4:]}={m['attribute']['accuracy']:.3f}/{m['relation']['accuracy']:.3f}"
                    for n, m in metrics.items()) + f" (attr/rel, {time.time() - started:.0f}s)")
                del model, tokens
                if cfg.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                if out:
                    _write(Path(out), _payload(cfg, corpus, rungs + [result]))
            rungs.append(result)
            for ds in (train, val, rung_dev["dev-seen"]):
                ds.path.unlink()
        payload = _payload(cfg, corpus, rungs)
        payload["complete"] = True
        if out:
            _write(Path(out), payload)
        return payload
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _payload(cfg: ReadoutPilotConfig, corpus: Any, rungs: List[Dict[str, Any]]) -> Dict[str, Any]:
    settings = asdict(cfg)
    settings.pop("work_dir")
    return {"harness": HARNESS, "scope": "sanity", "counts_as_evidence": False, "gate_status": "BLOCKED",
            "complete": False, "config": settings, "config_hash": sha256_obj(settings),
            "source_sha256": sha256_file(__file__), "split_manifest_hash": corpus.plan.sealed_hash,
            "held_out_combinations": [list(t) for t in corpus.ladder.held_out],
            "health": health(rungs), "rungs": rungs}


def _write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
