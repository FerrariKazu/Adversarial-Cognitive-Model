"""Evaluate RHAN and frozen comparators on dev-pilot expansion sequences.

Colab-ready: all paths/params configurable via environment variables (defaults
shown). Mirrors scripts/g5_eval_pilot_r3c.py but uses the FROZEN calibration
temperature (interp B) and the confirmatory bootstrap convention (10,000 reps,
seed 20261205).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Fail fast with an actionable message if the checkout is stale/partial (e.g. the
# default `main` branch, which does not contain rhan_atlas at all).
try:
    import rhan_atlas.data  # noqa: F401
except Exception as _e:
    raise SystemExit(
        "rhan_atlas.data is not importable from this checkout.\n"
        "This script must run from the `rhan-exp` branch, which contains the "
        "rhan_atlas package. Re-clone with:\n"
        "  git clone -b rhan-exp https://github.com/FerrariKazu/Adversarial-Cognitive-Model.git /content/repo\n"
        f"Original error: {_e!r}"
    )

from rhan_atlas.evaluation.bootstrap import category_balanced_paired_bootstrap
from rhan_atlas.evaluation.ap_conventions import ap_all_point
from rhan_atlas.evaluation.detection import (
    Box,
    DetectionCandidate,
    GroundTruth,
    match_detections,
)
from rhan_atlas.evaluation.detection_calibration import (
    detection_calibration_labels,
    binary_ece,
    binary_brier,
    binary_nll,
)
from rhan_atlas.evaluation.prior_only import prior_only_candidates, QUERIES_PER_FRAME
from rhan_atlas.training.detector import QueryDetectorHead

BASE = REPO_ROOT / "RHAN-ATLAS" / "14_VALIDATION"

def _env(key, default):
    return os.environ.get(key, default)

def _resolve_manifest(env_key, candidates):
    """Resolve a manifest path: env override only if file exists, else first existing candidate."""
    ev = os.environ.get(env_key)
    if ev and Path(ev).is_file():
        return Path(ev)
    for name in candidates:
        p = BASE / name
        if p.is_file():
            return p
    # glob fallback by suffix of first candidate
    for p in sorted(BASE.glob("*.json")):
        if candidates and candidates[0].split("_")[-1].lower() in p.name.lower():
            return p
    return BASE / candidates[0]

PILOT_FEAT = _resolve_manifest("PILOT_FEAT", [
    "G5_R3C_PILOT_FEATURES_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_FEATURES_MANIFEST.json",
])
PILOT_ANN = _resolve_manifest("PILOT_ANN", [
    "G5_R3C_PILOT_ANNOTATION_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_ANNOTATION_MANIFEST.json",
])
PILOT_MANIFEST = _resolve_manifest("PILOT_MANIFEST", [
    "G5_R3C_PILOT_ACQUISITION.json",
    "G5_RHAN_R3_FUTURE_PILOT_MANIFEST.json",
    "G5_DEV_PILOT_EXPANSION_MANIFEST.json",
])
DEV_FEAT = _resolve_manifest("DEV_FEAT", ["G5_DEV_FEATURES_MANIFEST.json"])
DEV_ANN = _resolve_manifest("DEV_ANN", ["G5_DEV_ANNOTATION_MANIFEST_ALL.json"])
MODELSEL = _resolve_manifest("MODELSEL", ["G5_R3_MODEL_SELECTION_MANIFEST.json"])
CKPT = Path(_env("CKPT", str(REPO_ROOT / "checkpoints" / "rhan_head_r3c.pt")))
T = float(_env("T", "0.4385987576976335"))
OUT = Path(_env("OUT", str(BASE / "G5_DEV_PILOT_EXPANSION_EVAL.json")))

GRID = 8
DENSE_GRID = 12
DENSE_SIZES = (0.25, 0.40, 0.60)
NMS_IOU = 0.50


def load_tiles(fp):
    with np.load(REPO_ROOT / fp) as p:
        t = p["tile_features"].astype(np.float64)
    side = int(round(t.shape[0] ** 0.5))
    return t.reshape(side, side, t.shape[1]) if False else t


def _normalise_rows(m):
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


def _box_mask(box, side):
    centres = (np.arange(side) + 0.5) / side
    rows, cols = np.meshgrid(centres, centres, indexing="ij")
    return (rows >= box.y1) & (rows < box.y2) & (cols >= box.x1) & (cols < box.x2)


def _dense_boxes():
    boxes = []
    for size in DENSE_SIZES:
        for row in range(DENSE_GRID):
            for col in range(DENSE_GRID):
                cx = (col + 0.5) / DENSE_GRID
                cy = (row + 0.5) / DENSE_GRID
                half = size / 2.0
                x0, y0 = max(0.0, cx - half), max(0.0, cy - half)
                x1, y1 = min(1.0, cx + half), min(1.0, cy + half)
                if x1 > x0 and y1 > y0:
                    boxes.append((x0, y0, x1, y1))
    return boxes


def _nms(boxes, scores, limit=64):
    order = np.argsort(-np.asarray(scores))
    kept = []
    kept_boxes = []
    for index in order:
        box = Box(*boxes[index])
        if all(box.iou(other) < NMS_IOU for other in kept_boxes):
            kept.append(int(index))
            kept_boxes.append(box)
            if len(kept) == limit:
                break
    return kept


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _make_frame_manifest(sequence_id, frame_id, category):
    from rhan_atlas.evaluation.g5_contract import FrameManifest, FrameRecord
    frames = [FrameRecord(sequence_id=sequence_id, frame_id=frame_id, has_ground_truth=True)]
    fm = FrameManifest(frames=tuple(frames), sequence_categories={sequence_id: category})
    return fm


def main():
    pilot_feat_records = json.loads(PILOT_FEAT.read_text())["records"]
    pilot_ann_records = json.loads(PILOT_ANN.read_text())["records"]
    # pilot_manifest is optional (unused except for logging); tolerate absence.
    try:
        pilot_manifest = json.loads(PILOT_MANIFEST.read_text())
    except FileNotFoundError:
        pilot_manifest = None

    feat_by_key = {(r["category"], r["sequence_id"], r["frame_id"]): r for r in pilot_feat_records}
    ann_by_key = {(r["category"], r["sequence_id"], r["frame_id"]): r for r in pilot_ann_records}

    # prototypes from R3 training only (exclude model-selection seqs)
    ms = json.loads(MODELSEL.read_text())
    sel_seqs = set(s["sequence_id"] for s in ms["model_selection_sequences"])
    dev_feat = {(r["category"], r["sequence_id"], r["frame_id"]): r for r in json.loads(DEV_FEAT.read_text())["records"]}
    dev_anns = json.loads(DEV_ANN.read_text())["records"]
    prototype_sum = defaultdict(lambda: np.zeros(768))
    prototype_count = defaultdict(int)
    for r in dev_anns:
        if r.get("partition") != "train":
            continue
        if r["sequence_id"] in sel_seqs:
            continue
        key = (r["category"], r["sequence_id"], r["frame_id"])
        fr = dev_feat.get(key)
        if fr is None:
            continue
        tiles = np.load(REPO_ROOT / fr["feature_path"])["tile_features"].astype(np.float64)
        side = int(round(tiles.shape[0] ** 0.5))
        tiles_r = tiles.reshape(side, side, 768)
        mask = _box_mask(Box(*r["box"]), side)
        if not mask.any():
            continue
        unit = _normalise_rows(tiles_r[mask]).mean(axis=0)
        prototype_sum[r["category"]] += unit
        prototype_count[r["category"]] += 1
    prototypes = {}
    for cat in prototype_sum:
        v = prototype_sum[cat] / prototype_count[cat]
        prototypes[cat] = v / np.linalg.norm(v)

    # RHAN head
    head = QueryDetectorHead()
    head.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head.to(device).eval()

    dense_boxes = _dense_boxes()

    methods = ["rhan", "prior_only", "dino_prototype_dense64"]
    pooled = {m: [] for m in methods}
    ground_truths = []

    rhan_best_iou = []
    rhan_top1_hit = []
    rhan_topk_recall = {1: 0, 5: 0, 10: 0, 64: 0}
    rhan_score_iou_pairs = []
    rhan_distinct = []
    rhan_n = 0
    rhan_cal_scores = []
    rhan_cal_labels = []

    seq_groups = defaultdict(list)
    for r in pilot_ann_records:
        seq_groups[(r["category"], r["sequence_id"])].append(r)

    for (category, sequence_id), group in sorted(seq_groups.items()):
        for record in group:
            key = (category, sequence_id, record["frame_id"])
            fr = feat_by_key.get(key)
            if fr is None:
                continue
            tiles = np.load(REPO_ROOT / fr["feature_path"])["tile_features"].astype(np.float64)
            side = int(round(tiles.shape[0] ** 0.5))
            tiles_r = tiles.reshape(side, side, 768)
            gt_box = Box(*record["box"])
            gt = GroundTruth(box=gt_box, category=category, sequence_id=sequence_id, frame_id=record["frame_id"])
            ground_truths.append(gt)

            # RHAN
            with torch.no_grad():
                x = torch.tensor(tiles.reshape(1, 64, 768), dtype=torch.float32).to(device)
                lo, bo = head(x)
                lo = lo[0].cpu().numpy()
                bo = bo[0].cpu().numpy()
            scores_raw = np.array([_sigmoid(float(l)) for l in lo])
            scores_cal = np.array([_sigmoid(float(l) / T) for l in lo])
            rhan_cands = []
            ious = []
            for qi in range(64):
                cx, cy, w, h = bo[qi]
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                x1 = min(max(x1, 0.0), 1.0); y1 = min(max(y1, 0.0), 1.0)
                x2 = min(max(x2, 0.0), 1.0); y2 = min(max(y2, 0.0), 1.0)
                if x2 < x1: x2 = x1
                if y2 < y1: y2 = y1
                try:
                    pb = Box(x1, y1, x2, y2)
                except ValueError:
                    pb = Box(0, 0, 0, 0)
                iou = gt_box.iou(pb)
                ious.append(iou)
                rhan_score_iou_pairs.append((float(scores_cal[qi]), iou))
                rhan_cands.append(DetectionCandidate(
                    box=pb, score=float(scores_cal[qi]), category=category,
                    sequence_id=sequence_id, frame_id=record["frame_id"],
                    candidate_id=f"rhan-{qi:02d}"))
            rhan_best_iou.append(max(ious))
            top1_idx = int(np.argmax(scores_cal))
            rhan_top1_hit.append(1.0 if ious[top1_idx] >= 0.5 else 0.0)
            sorted_idx = np.argsort(scores_cal)[::-1]
            for k in (1, 5, 10, 64):
                if any(ious[i] >= 0.5 for i in sorted_idx[:k]):
                    rhan_topk_recall[k] += 1
            rounded = set(tuple(np.round(bo[qi], 3)) for qi in range(64))
            rhan_distinct.append(len(rounded))
            rhan_n += 1
            match = match_detections(rhan_cands, [gt], iou_threshold=0.5, class_aware=True)
            matched_idx = set(match.matched_pred_indices)
            for qi in range(64):
                rhan_cal_scores.append(float(scores_cal[qi]))
                rhan_cal_labels.append(1 if qi in matched_idx else 0)

            pooled["rhan"].extend(rhan_cands)

            # prior_only
            prior_cands = prior_only_candidates(
                _make_frame_manifest(sequence_id, record["frame_id"], category),
                category_names=[category],
            )
            pooled["prior_only"].extend(prior_cands)

            # dino prototype
            proto = prototypes.get(category)
            if proto is not None:
                unit = _normalise_rows(tiles_r)
                raw = []
                boxes_list = dense_boxes
                for (x0, y0, x1, y1) in boxes_list:
                    mask = _box_mask(Box(x0, y0, x1, y1), side)
                    if mask.any():
                        raw.append(float((unit[mask] @ proto).mean()))
                    else:
                        raw.append(-1.0)
                scores = np.array(raw)
                lo_v, hi_v = float(scores.min()), float(scores.max())
                if hi_v > lo_v:
                    scores = 0.05 + 0.95 * (scores - lo_v) / (hi_v - lo_v)
                else:
                    scores = np.full_like(scores, 0.5)
                keep = _nms(boxes_list, scores, 64)
                dino_cands = []
                for slot, idx in enumerate(keep):
                    x0, y0, x1, y1 = boxes_list[idx]
                    try:
                        pb = Box(x0, y0, x1, y1)
                    except ValueError:
                        pb = Box(0, 0, 0, 0)
                    dino_cands.append(DetectionCandidate(
                        box=pb, score=float(scores[idx]), category=category,
                        sequence_id=sequence_id, frame_id=record["frame_id"],
                        candidate_id=f"dino-{slot:02d}"))
                pooled["dino_prototype_dense64"].extend(dino_cands)

    # per-sequence AP50
    def per_sequence_ap(method_preds):
        by_seq_preds = defaultdict(list)
        for c in method_preds:
            by_seq_preds[c.sequence_id].append(c)
        out = {}
        for seq_id in set(g.sequence_id for g in ground_truths):
            seq_gts = [g for g in ground_truths if g.sequence_id == seq_id]
            seq_preds = by_seq_preds.get(seq_id, [])
            cat = seq_gts[0].category if seq_gts else None
            ap = ap_all_point(seq_preds, seq_gts, iou_threshold=0.5, class_aware=True, category=cat, tie_mode="group")
            out[seq_id] = ap
        return out

    seq_ap = {}
    for m in methods:
        seq_ap[m] = per_sequence_ap(pooled[m])

    def cat_balanced(seq_ap_map):
        seq_cat = {}
        for g in ground_truths:
            seq_cat[g.sequence_id] = g.category
        cats = sorted(set(seq_cat.values()))
        per_cat = {}
        for cat in cats:
            seqs = [s for s, c in seq_cat.items() if c == cat]
            vals = [seq_ap_map[s] for s in seqs if s in seq_ap_map]
            per_cat[cat] = float(np.mean(vals)) if vals else float("nan")
        return float(np.mean([v for v in per_cat.values() if v == v])), per_cat

    cat_balanced_overall = {}
    per_cat_ap = {}
    for m in methods:
        cb, pc = cat_balanced(seq_ap[m])
        cat_balanced_overall[m] = cb
        per_cat_ap[m] = pc

    per_seq_out = {m: seq_ap[m] for m in methods}

    mean_best_iou = float(np.mean(rhan_best_iou)) if rhan_best_iou else None
    top1_hit_rate = float(np.mean(rhan_top1_hit)) if rhan_top1_hit else None
    recall_topk = {f"top{k}": (rhan_topk_recall[k] / rhan_n) for k in (1, 5, 10, 64)}
    distinct_mean = float(np.mean(rhan_distinct)) if rhan_distinct else None
    from scipy.stats import spearmanr
    if rhan_score_iou_pairs:
        s_arr = np.array([p[0] for p in rhan_score_iou_pairs])
        i_arr = np.array([p[1] for p in rhan_score_iou_pairs])
        rho = spearmanr(s_arr, i_arr)[0]
        spearman = float(rho) if rho == rho else None
    else:
        spearman = None

    scores_arr = np.array(rhan_cal_scores)
    labels_arr = np.array(rhan_cal_labels)
    nll = binary_nll(scores_arr, labels_arr)
    brier = binary_brier(scores_arr, labels_arr)
    ece = binary_ece(scores_arr, labels_arr)

    seq_cat_map = {g.sequence_id: g.category for g in ground_truths}
    seq_cat_map = {s: c for s, c in {(g.sequence_id, g.category) for g in ground_truths}}
    sequence_categories = {sid: seq_cat_map[sid] for sid in seq_ap["rhan"]}

    bs1 = category_balanced_paired_bootstrap(
        seq_ap["rhan"], seq_ap["prior_only"], sequence_categories,
        n_resamples=10000, seed=20261205, alpha=0.05)
    bs2 = category_balanced_paired_bootstrap(
        seq_ap["rhan"], seq_ap["dino_prototype_dense64"], sequence_categories,
        n_resamples=10000, seed=20261205, alpha=0.05)

    result = {
        "schema": "rhan-atlas/g5-dev-pilot-expansion-evaluation/v1",
        "status": "ACTUAL",
        "date": "2026-12-05",
        "pilot_frames": len(pilot_ann_records),
        "pilot_sequences": len(seq_groups),
        "pilot_usable_sequences": len(set(r["sequence_id"] for r in pilot_ann_records)),
        "methods": methods,
        "category_balanced_macro_ap50": cat_balanced_overall,
        "per_category_ap50": per_cat_ap,
        "per_sequence_ap50": per_seq_out,
        "rhan_diagnostics": {
            "mean_best_iou": mean_best_iou,
            "top1_hit_rate": top1_hit_rate,
            "recall_at_iou50": recall_topk,
            "distinct_boxes_per_frame_mean": distinct_mean,
            "score_iou_spearman_global": spearman,
            "frames_evaluated": rhan_n,
        },
        "calibration": {
            "temperature": T,
            "n_candidates": len(rhan_cal_scores),
            "n_tp": int(sum(rhan_cal_labels)),
            "nll": nll,
            "brier": brier,
            "ece": ece,
        },
        "paired_bootstrap": {
            "delta1_rhan_minus_prior": bs1.to_dict(),
            "delta2_rhan_minus_dino": bs2.to_dict(),
        },
        "option_B": {
            "LCB95_delta1": bs1.lower,
            "LCB95_delta2": bs2.lower,
            "delta1_gt_0.10": bool(bs1.lower > 0.10),
            "delta2_gt_0.10": bool(bs2.lower > 0.10),
            "option_B_pass": bool(bs1.lower > 0.10 and bs2.lower > 0.10),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["option_B"], indent=2))
    print("macro AP50:", cat_balanced_overall)


if __name__ == "__main__":
    raise SystemExit(main())