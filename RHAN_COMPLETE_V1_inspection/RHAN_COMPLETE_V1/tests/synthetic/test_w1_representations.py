"""W1 on synthetic fixtures: representation comparison, slot attention, object encoder, W0 head.
Results here validate CODE PATHS and relative behaviour on a fixture whose structure we control; they say
nothing about real images (the global-vs-mask gap is built into the generator)."""
import numpy as np
import pytest
import torch

from rhan.core.provenance import SplitRole
from rhan.datasets import make_multiview_dataset, make_tracking_scenes, stratified_partition
from rhan.datasets.splits import indices_for
from rhan.objects import (ObjectEncoderConfig, SlotConfig, camera_pose_features, compare_representations, matched_iou,
                          random_partition_iou, train_mask_head, train_object_encoder, train_slot_autoencoder)
from rhan.perception import HeadConfig, fit_linear_probe, train_semantic_head
from rhan.training import TrainConfig


@pytest.fixture(scope="module")
def mv():
    d = make_multiview_dataset(n_classes=6, seqs_per_class=14, frames=8, dim=24, side=8, seed=11)
    parts = stratified_partition({s: str(d.labels[i[0]]) for s, i in d.seq_index.items()})
    return d, parts


def _tc(**kw):
    base = dict(stage_id="t", max_steps=150, batch_size=32, lr=3e-3, warmup_steps=5, eval_every_steps=50, checkpoint_every_steps=150,
                amp=False, ddp="off")
    base.update(kw)
    return TrainConfig(**base)


def test_representation_comparison_with_predicted_masks(mv, tmp_path):
    d, parts = mv
    tr, va, te = (indices_for(d.seq_ids, parts, r) for r in (SplitRole.TRAIN, SplitRole.DEV, SplitRole.TEST))
    head, res = train_mask_head(d.patches[tr], d.mask[tr], d.patches[va], d.mask[va], d.side, _tc(), tmp_path / "mh")
    out = compare_representations(d, tr, te, head, n_boot=300)
    acc = {k: v["accuracy"]["estimate"] for k, v in out.items()}
    # predicted-mask pooling is production-allowed, oracle is not
    assert out["mask_predicted"]["production_allowed"] and not out["mask_oracle"]["production_allowed"]
    assert out["mask_predicted"]["mask_source"] == "PREDICTED" and out["mask_oracle"]["mask_source"] == "GROUND_TRUTH_ORACLE"
    # fixture design property: object-centric pooling beats the global CLS; oracle is (about) an upper bound
    assert acc["mask_predicted"] > acc["global_cls"] + 0.05, acc
    assert acc["mask_oracle"] >= acc["mask_predicted"] - 0.05, acc
    for v in out.values():
        a = v["accuracy"]
        assert a["lo"] <= a["estimate"] <= a["hi"] and a["n_clusters"] == len(set(np.array(d.seq_ids)[te]))
    d_ = out["mask_predicted"]["acc_diff_vs_global_cls"]
    assert d_["lo"] < d_["estimate"] < d_["hi"]


def test_comparison_refuses_overlapping_train_test(mv):
    d, parts = mv
    tr = indices_for(d.seq_ids, parts, SplitRole.TRAIN)
    with pytest.raises(AssertionError):
        compare_representations(d, tr, tr[:10], None, n_boot=10)


def test_w0_semantic_head_trains_and_selects_best_on_dev(mv, tmp_path):
    d, parts = mv
    tr, va, te = (indices_for(d.seq_ids, parts, r) for r in (SplitRole.TRAIN, SplitRole.DEV, SplitRole.TEST))
    hc = HeadConfig(in_dim=24, n_classes=6, kind="mlp", hidden=64, dropout=0.1)
    head, res = train_semantic_head(d.cls[tr], d.labels[tr], d.cls[va], d.labels[va], hc, _tc(max_steps=200, lr=5e-3), tmp_path / "h")
    assert res.status == "DONE" and res.best_metric is not None
    acc = (head.logits_np(d.cls[te]).argmax(1) == d.labels[te]).mean()
    probe = fit_linear_probe(d.cls[tr], d.labels[tr], 6, l2=1e-1)
    pacc = (probe.predict(d.cls[te]) == d.labels[te]).mean()
    assert acc > 1 / 6 + 0.25 and abs(acc - pacc) < 0.2


def test_object_conditioned_head_requires_conditioning_and_uses_it(mv, tmp_path):
    d, parts = mv
    tr, va = (indices_for(d.seq_ids, parts, r) for r in (SplitRole.TRAIN, SplitRole.DEV))
    m = d.mask.reshape(len(d), -1, 1)
    obj = (d.patches * m).sum(1) / m.sum(1)
    hc = HeadConfig(in_dim=24, n_classes=6, kind="linear", cond_dim=24)
    head, _ = train_semantic_head(d.cls[tr], d.labels[tr], d.cls[va], d.labels[va], hc, _tc(max_steps=100), tmp_path / "c",
                                  cond_tr=obj[tr], cond_val=obj[va])
    with pytest.raises(ValueError):
        head(torch.from_numpy(d.cls[:2]))
    a = head.logits_np(d.cls[va], obj[va])
    b = head.logits_np(d.cls[va], obj[va][::-1].copy())
    assert not np.allclose(a, b)


def test_untrained_head_refuses_to_run():
    from rhan.perception import SemanticHead
    h = SemanticHead(HeadConfig(in_dim=4, n_classes=2))
    with pytest.raises(RuntimeError):
        h(torch.zeros(1, 4))


def _slot_data():
    sc = make_tracking_scenes(n_scenes=300, T=4, K=3, dim=24, side=8, seed=0, radius=0.22, noise=0.3, n_prototypes=6)
    S, T = sc.patches.shape[:2]
    return sc.patches.reshape(S * T, 64, 24), sc.masks.reshape(S * T, 3, 64), int(0.75 * S * T)


@pytest.mark.slow
def test_slot_attention_unsupervised_beats_random_partition_across_seeds(tmp_path):
    """Slot Attention is seed-sensitive, so the claim is made over several seeds, not one run.
    (Observed on this fixture over 4 seeds: matched IoU 0.48-0.63 vs 0.157 random.)"""
    P, G, n = _slot_data()
    base = random_partition_iou(G[n:], 4).mean()
    ious = []
    for seed in (1, 2):
        cfg = SlotConfig(in_dim=24, side=8, n_slots=4, slot_dim=32, iters=3, decoder_hidden=64)
        tc = _tc(seed=seed, max_steps=1200, batch_size=64, lr=1e-3, warmup_steps=20, eval_every_steps=300,
                 checkpoint_every_steps=1200, best_metric="val_loss")
        m, res = train_slot_autoencoder(P[:n], P[n:], cfg, tc, tmp_path / f"sa{seed}", gt_val=G[n:])
        assert res.last_metrics["eval_val_loss"] < 0.95        # reconstructs better than the mean feature
        ious.append(matched_iou(m.infer(torch.from_numpy(P[n:]))["alpha"].numpy(), G[n:]).mean())
    assert min(ious) > base + 0.1 and np.mean(ious) > base + 0.2, (ious, base)


@pytest.mark.slow
def test_slot_attention_mask_supervision_path_runs_and_is_not_claimed_to_help(tmp_path):
    """The optional supervised-mask loss is exercised (Hungarian-matched BCE with GT as TRAINING targets). On this fixture it
    did NOT outperform the unsupervised objective (see IMPLEMENTATION_DECISIONS D-010), so the default stays 0."""
    P, G, n = _slot_data()
    cfg = SlotConfig(in_dim=24, side=8, n_slots=4, slot_dim=32, iters=3, decoder_hidden=64, supervised_weight=1.0)
    tc = _tc(max_steps=600, batch_size=64, lr=1e-3, warmup_steps=20, eval_every_steps=200, checkpoint_every_steps=600,
             best_metric="val_matched_iou", best_mode="max")
    m, res = train_slot_autoencoder(P[:n], P[n:], cfg, tc, tmp_path / "sas", gt_tr=G[:n], gt_val=G[n:])
    iou = matched_iou(m.infer(torch.from_numpy(P[n:]))["alpha"].numpy(), G[n:]).mean()
    assert np.isfinite(iou) and iou > 2 * random_partition_iou(G[n:], 4).mean()
    with pytest.raises(ValueError):                                       # supervised mode without targets is refused
        train_slot_autoencoder(P[:n], P[n:], cfg, tc, tmp_path / "x")


def test_matched_iou_properties():
    gt = np.zeros((1, 2, 16)); gt[0, 0, :6] = 1; gt[0, 1, 8:12] = 1
    alpha = np.zeros((1, 3, 16)); alpha[0, 2, :6] = 1; alpha[0, 0, 8:12] = 1; alpha[0, 1, 6:8] = 1; alpha[0, 1, 12:] = 1
    np.testing.assert_allclose(matched_iou(alpha, gt), [[1.0, 1.0]])
    wrong = np.zeros((1, 3, 16)); wrong[0, 0] = 1
    assert matched_iou(wrong, gt).max() < 0.5


def test_object_encoder_identity_retrieval_on_heldout_objects(mv, tmp_path):
    d, parts = mv
    seqs = np.array(d.seq_ids)

    def pairs(idx_rows):
        xa, xb, pa, pb = [], [], [], []
        for s in sorted(set(seqs[idx_rows])):
            ii = np.where(seqs == s)[0]
            xa.append(d.cls[ii[0]]); xb.append(d.cls[ii[-1]])
            pa.append(camera_pose_features(d.cameras[ii[0]])); pb.append(camera_pose_features(d.cameras[ii[-1]]))
        return np.array(xa), np.array(xb), np.array(pa), np.array(pb)

    tr, va = (indices_for(d.seq_ids, parts, r) for r in (SplitRole.TRAIN, SplitRole.TEST))
    xa, xb, pa, pb = pairs(tr)
    va_a, va_b, _, _ = pairs(va)
    cfg = ObjectEncoderConfig(in_dim=24, id_dim=16, view_dim=8, hidden=64)
    enc, res = train_object_encoder(xa, xb, pa, pb, (va_a, va_b), cfg, _tc(max_steps=200, batch_size=32, lr=3e-3,
                                    eval_every_steps=50, best_metric="val_loss"), tmp_path / "enc")
    za, zb = enc.embed(va_a), enc.embed(va_b)
    top1 = ((za @ zb.T).argmax(1) == np.arange(len(za))).mean()
    assert top1 > 5.0 / len(za), (top1, len(za))               # far above the 1/N chance level
    assert np.allclose(np.linalg.norm(za, axis=1), 1.0, atol=1e-5)
