"""W1 unit tests: pooling, providers, mask head, pipeline/ObjectState, relations, tracker."""
import numpy as np
import pytest
import torch

from rhan.core.errors import LeakageError
from rhan.core.provenance import MaskSource, Provenance
from rhan.datasets import make_multiview_dataset, make_tracking_scenes
from rhan.objects import (Detection, FullImageMaskProvider, ObjectPipeline, OracleMaskProvider, PredictedMaskProvider, Tracker,
                          TrackerConfig, box_from_mask, box_to_mask, centroid_from_mask, identity_metrics, mask_pool, roi_pool,
                          spatial_relations, train_mask_head)
from rhan.training import TrainConfig


def test_mask_pool_matches_manual_and_flags_empty():
    p = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    m = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.float32)
    out, empty = mask_pool(p, m)
    np.testing.assert_allclose(out[0].numpy(), p[0][[0, 2]].mean(0).numpy(), atol=1e-5)
    assert empty.tolist() == [False, True]
    np.testing.assert_allclose(out[1].numpy(), p[1].mean(0).numpy(), atol=1e-5)    # documented fallback = global mean


def test_box_roundtrip_and_empty_mask():
    m = torch.zeros(2, 36)
    mm = m.reshape(2, 6, 6)
    mm[0, 1:4, 2:5] = 1
    box, valid = box_from_mask(m, 6)
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(box[0].numpy(), [2 / 6, 1 / 6, 5 / 6, 4 / 6], atol=1e-6)
    np.testing.assert_allclose(box[1].numpy(), [0, 0, 1, 1])
    back = box_to_mask(box[:1], 6)
    assert back.sum() >= 9 and (back.reshape(6, 6)[1:4, 2:5] == 1).all()
    c = centroid_from_mask(m, 6)
    np.testing.assert_allclose(c[0].numpy(), [(3.5) / 6, (2.5) / 6], atol=1e-5)


def test_roi_pool_includes_background_mask_pool_does_not():
    d = make_multiview_dataset(n_classes=2, seqs_per_class=2, frames=2, dim=8, side=6, seed=0)
    p = torch.from_numpy(d.patches)
    gt = torch.from_numpy(d.mask.reshape(len(d), -1))
    box, _ = box_from_mask(gt, 6)
    mp, _ = mask_pool(p, gt)
    rp = roi_pool(p, box, 6)
    assert not torch.allclose(mp, rp)


def test_oracle_masks_refused_outside_ablation():
    d = make_multiview_dataset(n_classes=2, seqs_per_class=2, frames=2, dim=8, side=6, seed=0)
    prov = OracleMaskProvider(d.mask)
    with pytest.raises(LeakageError):
        ObjectPipeline(prov, 6)
    pipe = ObjectPipeline(prov, 6, oracle_ablation=True)
    st = pipe.perceive(d.patches[:3], [f"o{i}" for i in range(3)], d.cameras[:3], index=np.arange(3))
    assert all(s.mask_source == MaskSource.GROUND_TRUTH_ORACLE for s in st)


def test_oracle_provider_requires_index():
    d = make_multiview_dataset(n_classes=2, seqs_per_class=1, frames=2, dim=8, side=6, seed=0)
    with pytest.raises(ValueError):
        OracleMaskProvider(d.mask)(torch.zeros(1, 36, 8), 6)


def _trained_head(d, tmp_path, steps=150):
    seqs = sorted(d.seq_index)
    tr = np.array([s in set(seqs[::2]) for s in d.seq_ids])
    cfg = TrainConfig(stage_id="mask", max_steps=steps, batch_size=32, lr=3e-3, warmup_steps=5, eval_every_steps=40,
                      checkpoint_every_steps=60, amp=False, ddp="off", best_metric="val_loss")
    head, res = train_mask_head(d.patches[tr], d.mask[tr], d.patches[~tr], d.mask[~tr], d.side, cfg, tmp_path / "mh")
    return head, res, tr


def test_mask_head_learns_foreground_on_heldout_sequences(tmp_path):
    d = make_multiview_dataset(n_classes=6, seqs_per_class=12, frames=8, dim=24, side=8, seed=0)
    head, res, tr = _trained_head(d, tmp_path)
    assert res.status == "DONE"
    with torch.no_grad():
        lg = head(torch.from_numpy(d.patches[~tr]))
    gt = torch.from_numpy(d.mask[~tr].reshape(int((~tr).sum()), -1))
    iou = ((lg > 0).float() * gt).sum(1) / (((lg > 0).float() + gt) > 0).float().sum(1)
    full = (gt.sum(1) / gt.shape[1])        # IoU of the trivial 'everything is object' predictor
    assert iou.mean() > 0.7 and iou.mean() > full.mean() + 0.2


def test_pipeline_produces_typed_inferred_states(tmp_path):
    d = make_multiview_dataset(n_classes=4, seqs_per_class=8, frames=6, dim=24, side=8, seed=1)
    head, _, tr = _trained_head(d, tmp_path)
    pipe = ObjectPipeline(PredictedMaskProvider(head), d.side)
    idx = np.where(~tr)[0][:6]
    st = pipe.perceive(d.patches[idx], [f"o{i}" for i in range(len(idx))], [d.cameras[i] for i in idx], [int(d.frame_ids[i]) for i in idx])
    for s in st:
        assert s.provenance == Provenance.INFERRED and s.mask_source == MaskSource.PREDICTED
        assert s.appearance.shape == (24,) and 0 <= s.visibility <= 1 and s.pose_embedding.shape == (7,)
        s.require_not_predicted()
        x0, y0, x1, y1 = s.box_xyxy
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1


def test_full_image_provider_equals_global_mean():
    p = torch.randn(3, 16, 5)
    pooled, _ = mask_pool(p, FullImageMaskProvider()(p, 4))
    np.testing.assert_allclose(pooled.numpy(), p.mean(1).numpy(), atol=1e-6)


def test_spatial_relations_antisymmetry():
    from rhan.core.types import ObjectState
    mk = lambda i, b: ObjectState(f"o{i}", np.zeros(2, np.float32), b, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    s = [mk(0, (0.0, 0.0, 0.4, 0.4)), mk(1, (0.5, 0.1, 0.9, 0.5)), mk(2, (0.1, 0.1, 0.3, 0.3))]
    r = spatial_relations(s)
    np.testing.assert_allclose(r["dx"], -r["dx"].T, atol=1e-12)
    np.testing.assert_allclose(r["log_scale"], -r["log_scale"].T, atol=1e-12)
    assert r["contain"][0, 2] == pytest.approx(1.0) and r["contain"][2, 0] < 1.0
    assert r["iou"][0, 1] < 0.1 and np.allclose(np.diag(r["iou"]), 1.0)


# ----------------------------------------------------------------------------------------------- tracker
def _detections(sc, s, t):
    out, ids = [], []
    for k in range(sc.ids.shape[1]):
        if sc.visibility[s, t, k] < 0.15:
            continue
        m = sc.masks[s, t, k].reshape(-1)
        app = (sc.patches[s, t] * m[:, None]).sum(0) / m.sum()
        out.append(Detection(app, tuple(sc.boxes[s, t, k]), float(sc.visibility[s, t, k])))
        ids.append(int(sc.ids[s, k]))
    return out, ids


def test_tracker_keeps_identities_through_occlusion():
    sc = make_tracking_scenes(n_scenes=6, T=12, K=3, dim=24, side=8, seed=2, radius=0.2, noise=0.15)
    accs, sw = [], 0
    for s in range(sc.patches.shape[0]):
        trk = Tracker(TrackerConfig())
        pred, gt = [], []
        for t in range(sc.patches.shape[1]):
            dets, ids = _detections(sc, s, t)
            if not dets:
                continue
            trk.update(t, dets)
            pred.append(trk.last_assignment)
            gt.append(ids)
        m = identity_metrics(pred, gt)
        accs.append(m["id_accuracy"])
        sw += m["id_switches"]
    assert np.mean(accs) > 0.9, accs


def test_tracker_rejects_out_of_order_frames_and_marks_occluded_lost():
    trk = Tracker(TrackerConfig(max_age=2))
    a = np.ones(4)
    trk.update(0, [Detection(a, (0.1, 0.1, 0.3, 0.3))])
    with pytest.raises(ValueError):
        trk.update(0, [])
    st1 = trk.update(1, [])
    assert [s.status for s in st1] == ["OCCLUDED"]
    trk.update(2, [])
    trk.update(3, [])
    assert list(trk.tracks.values())[0].status == "LOST"
    # a lost identity is never silently reused
    trk.update(4, [Detection(a, (0.1, 0.1, 0.3, 0.3))])
    assert len(trk.tracks) == 2


def test_tracker_reacquires_after_short_occlusion_by_appearance():
    trk = Tracker(TrackerConfig(max_age=5))
    a = np.array([1.0, 0, 0, 0.2]); b = np.array([0, 1.0, 0, 0.2])
    trk.update(0, [Detection(a, (0.1, 0.1, 0.3, 0.3)), Detection(b, (0.6, 0.6, 0.8, 0.8))])
    ids0 = list(trk.last_assignment)
    trk.update(1, [Detection(b, (0.6, 0.6, 0.8, 0.8))])
    trk.update(2, [Detection(b, (0.6, 0.6, 0.8, 0.8)), Detection(a, (0.5, 0.2, 0.7, 0.4))])    # a reappears elsewhere
    assert trk.last_assignment[0] == ids0[1] and trk.last_assignment[1] == ids0[0]
