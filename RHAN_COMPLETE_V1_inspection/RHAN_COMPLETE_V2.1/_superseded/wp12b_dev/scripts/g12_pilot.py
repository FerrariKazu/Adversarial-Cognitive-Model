#!/usr/bin/env python3
"""G12 toy pilot: generate toy scenes, split, extract features, train arms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rhan.compositional.baselines import (
    ARM_NAMES, build_arm, kmeans_128_centers, generate_questions, encode_question,
    MaskPoolPredNotImplemented,
)
from rhan.compositional.generator import generate_toy_scenes, combination_ladder
from rhan.compositional.image_features import StubBackbone, extract_image_features
from rhan.compositional.splits import (
    build_split_plan, validate_split_plan, assert_sealed_untouched,
    select_held_out_combinations, select_held_out_relations, select_instance_holdout,
)


def _oracle_answer(toy, qtext: str) -> int:
    qs = qtext.lower()
    objs = list(toy.objects)
    if qs.startswith("existence"):
        # extract last two tokens as color shape
        toks = qs.split()
        # find color and shape in vocab
        color = None; shape = None
        for t in toks:
            if t in ("red","blue","green","yellow","purple","orange"):
                color = t
            if t in ("cube","sphere","cylinder","cone"):
                shape = t
        if color is None or shape is None:
            return 0
        return int(any(o.color == color and o.shape == shape for o in objs))
    if qs.startswith("relation"):
        toks = qs.split()
        shapes = [t for t in toks if t in ("cube","sphere","cylinder","cone")]
        if len(shapes) < 2:
            return 0
        s1, s2 = shapes[0], shapes[1]
        for a in objs:
            for b in objs:
                if a.shape == s1 and b.shape == s2 and a.x < b.x - 0.1:
                    return 1
        return 0
    return 0


def _attr_vec(toy, max_objects=6):
    colors = ["red", "blue", "green", "yellow", "purple", "orange"]
    shapes = ["cube", "sphere", "cylinder", "cone"]
    materials = ["matte", "shiny"]
    sizes = ["small", "large"]
    vec = []
    objs = list(toy.objects)
    for i in range(max_objects):
        if i < len(objs):
            o = objs[i]
            vec += [1.0 if o.color == c else 0.0 for c in colors]
            vec += [1.0 if o.shape == s else 0.0 for s in shapes]
            vec += [1.0 if o.material == m else 0.0 for m in materials]
            vec += [1.0 if o.size == s else 0.0 for s in sizes]
            vec += [float(o.x), float(o.y)]
        else:
            vec += [0.0] * (len(colors) + len(shapes) + len(materials) + len(sizes) + 2)
    return np.asarray(vec, dtype=np.float32)


def _run_rung(rung, scenes, toy_by_id, fixture_scenes, held, plan, backbone, q_dim, args):
    # filter train scenes by rung train_allowed
    allowed_set = set(rung["train_allowed"])
    def scene_allowed(sid):
        toy = toy_by_id[sid]
        for o in toy.objects:
            if o.attribute_triple() not in allowed_set:
                return False
        return True
    train_ids = [sid for sid in plan.splits["train"] if scene_allowed(sid)]
    # features
    patch_by_scene = {}
    km_by_scene = {}
    objfeat_by_scene = {}
    attr_by_scene = {}
    for sid, toy in toy_by_id.items():
        res = extract_image_features(backbone, toy.image, [m for m in toy.masks.values()])
        # reorder masks to object order
        masks_ordered = [toy.masks[o.id] for o in toy.objects]
        res = extract_image_features(backbone, toy.image, masks_ordered)
        patch_by_scene[sid] = res.patch_tokens
        km_by_scene[sid] = kmeans_128_centers(res.patch_tokens[None, ...], n_clusters=16, seed=args.seed)[0]
        objfeat_by_scene[sid] = np.stack([o.vector for o in res.objects]) if res.objects else np.zeros((1, 64), dtype=np.float32)
        attr_by_scene[sid] = _attr_vec(toy)
    # samples
    def make_samples(sids):
        out = []
        for sid in sids:
            toy = toy_by_id[sid]
            for qtext, ans in generate_questions(toy):
                out.append((sid, qtext, encode_question(qtext), int(ans)))
        return out
    train_samples = make_samples(train_ids)
    # training function for vector arms
    def train_vector_arm(arm_name, head_size):
        model = build_arm(arm_name, patch_dim=64, q_dim=q_dim, n_objects=4, head_size=head_size)
        if arm_name == "oracle_attrs":
            model._oracle = True
            model._head = None
            return model
        # build X
        X_list = []
        y_list = []
        for sid, qtext, qv, ans in train_samples:
            if arm_name == "prior_only":
                x = qv
            else:
                x = np.concatenate([attr_by_scene[sid], qv])
            X_list.append(x)
            y_list.append(ans)
        if arm_name == "prior_only":
            in_dim = q_dim
        else:
            in_dim = len(attr_by_scene[next(iter(attr_by_scene))]) + q_dim
        from rhan.compositional.baselines import SmallLinearHead, LargeMLPHead
        h = SmallLinearHead(in_dim) if head_size == "small" else LargeMLPHead(in_dim)
        if not X_list:
            model._head = h
            model._in_dim = in_dim
            return model
        X = torch.tensor(np.stack(X_list), dtype=torch.float32)
        y = torch.tensor(y_list, dtype=torch.float32)
        opt = torch.optim.Adam(h.parameters(), lr=0.01)
        for _ in range(args.steps):
            opt.zero_grad()
            logits = h(X)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            opt.step()
        # wrap in a callable container
        model._head = h
        model._in_dim = in_dim
        return model

    # For evaluation, vector arm predict
    def predict_vector(arm_name, model, sid, qv):
        if getattr(model, "_oracle", False):
            toy = toy_by_id[sid]
            # reconstruct qtext not available; use sample-level? We'll handle in evaluate separately
            return 0
        if arm_name == "prior_only":
            x = qv
        else:
            x = np.concatenate([attr_by_scene[sid], qv])
        with torch.no_grad():
            h = model._head
            logit = h(torch.tensor(x[None, :], dtype=torch.float32))
        return int((torch.sigmoid(logit).item()) >= 0.5)

    # token arm training
    def train_token_arm(arm_name, head_size):
        if arm_name == "maskpool_pred":
            raise MaskPoolPredNotImplemented("predicted masks not available")
        model = build_arm(arm_name, patch_dim=64, q_dim=q_dim, n_objects=4, head_size=head_size)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        # group samples by scene for batching
        for _ in range(args.steps):
            # one batch all train samples (small)
            if not train_samples:
                break
            # build batches of 8
            for start in range(0, len(train_samples), 8):
                batch = train_samples[start:start + 8]
                ys = torch.tensor([s[3] for s in batch], dtype=torch.float32)
                qvs = torch.tensor(np.stack([s[2] for s in batch]), dtype=torch.float32)
                opt.zero_grad()
                if arm_name in ("dense_xattn", "dense_reduced"):
                    pts = torch.tensor(np.stack([patch_by_scene[s[0]] for s in batch]), dtype=torch.float32)
                    logits = model(pts, qvs)
                elif arm_name == "kmeans_128":
                    c = torch.tensor(np.stack([km_by_scene[s[0]] for s in batch]), dtype=torch.float32)
                    logits = model(c, qvs)
                elif arm_name == "maskpool_gt":
                    of = torch.tensor(np.stack([objfeat_by_scene[s[0]] for s in batch]), dtype=torch.float32)
                    # pad to 4 objects
                    if of.shape[1] < 4:
                        pad = torch.zeros(of.shape[0], 4 - of.shape[1], of.shape[2])
                        of = torch.cat([of, pad], dim=1)
                    elif of.shape[1] > 4:
                        of = of[:, :4, :]
                    logits = model(of, qvs)
                else:
                    continue
                loss = F.binary_cross_entropy_with_logits(logits, ys)
                loss.backward()
                opt.step()
        model.eval()
        return model

    def predict_token(arm_name, model, sid, qv):
        model.eval()
        with torch.no_grad():
            q = torch.tensor(qv[None, :], dtype=torch.float32)
            if arm_name in ("dense_xattn", "dense_reduced"):
                pt = torch.tensor(patch_by_scene[sid][None, ...], dtype=torch.float32)
                logit = model(pt, q)
            elif arm_name == "kmeans_128":
                c = torch.tensor(km_by_scene[sid][None, ...], dtype=torch.float32)
                logit = model(c, q)
            elif arm_name == "maskpool_gt":
                of = torch.tensor(objfeat_by_scene[sid][None, ...], dtype=torch.float32)
                if of.shape[1] < 4:
                    pad = torch.zeros(1, 4 - of.shape[1], of.shape[2])
                    of = torch.cat([of, pad], dim=1)
                elif of.shape[1] > 4:
                    of = of[:, :4, :]
                logit = model(of, q)
            else:
                raise RuntimeError(arm_name)
        return int((torch.sigmoid(logit).item()) >= 0.5)

    # evaluate
    def evaluate_arm(arm_name, model, sids):
        samples = make_samples(sids)
        if not samples:
            return 0.0
        correct = 0
        for sid, qtext, qv, ans in samples:
            if arm_name == "oracle_attrs":
                pred = _oracle_answer(toy_by_id[sid], qtext)
            elif arm_name == "prior_only":
                pred = predict_vector(arm_name, model, sid, qv)
            else:
                pred = predict_token(arm_name, model, sid, qv)
            correct += int(pred == ans)
        return correct / len(samples)

    results = {"rung": rung["train_fraction"], "arms": {}}
    for arm in ARM_NAMES:
        for head_size in ("small", "large"):
            if arm == "maskpool_pred":
                results["arms"].setdefault(arm, {})[head_size] = {"status": "not_implemented", "params": 0}
                continue
            try:
                if arm in ("prior_only", "oracle_attrs"):
                    model = train_vector_arm(arm, head_size)
                else:
                    model = train_token_arm(arm, head_size)
            except Exception as e:
                results["arms"].setdefault(arm, {})[head_size] = {"error": str(e)}
                continue
            # params
            if arm == "oracle_attrs":
                params = 0
            elif arm in ("prior_only",) and hasattr(model, "_head") and model._head is not None:
                params = sum(p.numel() for p in model._head.parameters())
            elif hasattr(model, "trainable_params"):
                params = model.trainable_params()
            else:
                params = sum(p.numel() for p in model.parameters() if p.requires_grad) if hasattr(model, "parameters") else 0
            # evaluate on partitions
            metrics = {}
            for part in ("dev-in", "dev-comp-easy", "dev-comp-hard", "dev-comp-rel", "dev-instance"):
                sids = list(plan.splits.get(part, ()))
                if not sids:
                    metrics[part] = None
                    continue
                acc = evaluate_arm(arm, model, sids)
                metrics[part] = float(acc)
            results["arms"].setdefault(arm, {})[head_size] = {
                "params": int(params),
                "metrics": metrics,
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-scenes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    backbone = StubBackbone(patch_size=16, dim=64, seed=args.seed)
    q_dim = len(encode_question("existence is there a red cube"))

    ladder = combination_ladder(seed=args.seed)
    scenes = generate_toy_scenes(args.n_scenes, None, seed=args.seed, views_per_scene=3,
                                 n_objects_range=(4, 4))
    toy_by_id = {s.scene_id: s for s in scenes}
    fixture_scenes = [s.to_fixture_scene() for s in scenes]
    held = list(ladder.held_out)
    instance_holdout = select_instance_holdout(fixture_scenes, held, seed=args.seed)
    held_rel = select_held_out_relations(fixture_scenes, held, seed=args.seed)
    plan = build_split_plan(fixture_scenes, held, instance_holdout=instance_holdout,
                            held_out_relations=held_rel, seed=args.seed, match_size=True)
    issues = validate_split_plan(plan, fixture_scenes)
    # sealed hash before
    sealed_hash_before = plan.sealed_hash
    # sanity: held-out absent from training
    by_id = {s.scene_id: s for s in fixture_scenes}
    held_set = set(tuple(t) for t in held)
    train_leak = any(set(by_id[sid].object_combo_set()) & held_set for sid in plan.splits["train"])
    # oracle dev-in accuracy placeholder filled after run; size confound check
    size_ok = not any("confounded with scene size" in x for x in issues)
    sealed_ok = (sealed_hash_before == plan.sealed_hash)

    if issues or train_leak or not size_ok or not sealed_ok:
        print("SANITY FAILED")
        if issues:
            print("split issues:", issues)
        if train_leak:
            print("held-out combination present in training scenes")
        if not size_ok:
            print("size confound check failed")
        if not sealed_ok:
            print("sealed hash changed")
        sys.exit(1)

    # run all rungs
    rung_results = []
    for rung in ladder:
        rr = _run_rung(rung, scenes, toy_by_id, fixture_scenes, held, plan, backbone, q_dim, args)
        rung_results.append(rr)

    # oracle ceiling check on dev-in (first rung)
    first = rung_results[0]
    oracle_acc = None
    try:
        oracle_acc = first["arms"]["oracle_attrs"]["large"]["metrics"]["dev-in"]
        if oracle_acc is None:
            oracle_acc = first["arms"]["oracle_attrs"]["small"]["metrics"]["dev-in"]
    except Exception:
        oracle_acc = None
    sanity_oracle_ok = (oracle_acc is not None and oracle_acc >= 0.6)
    prior_acc = None
    try:
        prior_acc = first["arms"]["prior_only"]["small"]["metrics"]["dev-in"]
    except Exception:
        prior_acc = None

    if not sanity_oracle_ok:
        print("SANITY FAILED")
        print(f"oracle dev-in accuracy {oracle_acc} below ceiling 0.6")
        sys.exit(1)

    # sealed untouched after
    used = [sid for part in plan.splits for sid in plan.splits[part]]
    try:
        assert_sealed_untouched(plan, used)
    except Exception as e:
        print("SANITY FAILED")
        print(str(e))
        sys.exit(1)

    payload = {
        "harness": "g12-toy-pilot/0.1",
        "status": "DEV_PILOT",
        "counts_as_evidence": False,
        "hypothesis": "two-sided: object-centric vs dense representation; sign flips with head size and data size",
        "seed": int(args.seed),
        "n_scenes": len(scenes),
        "split_sizes": {k: len(v) for k, v in plan.splits.items()},
        "sealed_hash": plan.sealed_hash,
        "sanity": {
            "oracle_dev_in_accuracy": oracle_acc,
            "oracle_ceiling": 0.6,
            "prior_only_dev_in_accuracy": prior_acc,
            "size_confond_ok": size_ok,
            "sealed_hash_unchanged": sealed_ok,
            "held_out_absent_from_train": not train_leak,
        },
        "rungs": rung_results,
        "param_counts": {
            arm: {hs: (rung_results[0]["arms"].get(arm, {}).get(hs, {}).get("params")) for hs in ("small", "large")}
            for arm in ARM_NAMES
        },
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    print("SANITY OK")
    print(json.dumps({"oracle_dev_in": oracle_acc, "prior_only_dev_in": prior_acc, "n_scenes": len(scenes)}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()