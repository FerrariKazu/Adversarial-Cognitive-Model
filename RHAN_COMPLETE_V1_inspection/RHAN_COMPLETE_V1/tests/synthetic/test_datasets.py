"""Synthetic generators, CO3D adapter/audit on a fake tree, splits, video/manifest adapters."""
import gzip
import json

import numpy as np
import pytest

from rhan.core.errors import DataAuditError, LeakageError
from rhan.core.provenance import SplitRole
from rhan.datasets import (CO3DAdapter, FrameFolderAdapter, MultiViewManifestAdapter, audit_co3d, check_disjoint,
                           make_multiview_dataset, make_tracking_scenes, partition_hash, stratified_partition,
                           write_fake_co3d, write_png_dataset)
from rhan.datasets.splits import indices_for


def test_multiview_dataset_shapes_and_determinism():
    a = make_multiview_dataset(n_classes=4, seqs_per_class=3, frames=5, dim=16, side=6, seed=3)
    b = make_multiview_dataset(n_classes=4, seqs_per_class=3, frames=5, dim=16, side=6, seed=3)
    c = make_multiview_dataset(n_classes=4, seqs_per_class=3, frames=5, dim=16, side=6, seed=4)
    N = 4 * 3 * 5
    assert len(a) == N and a.patches.shape == (N, 36, 16) and a.grid_feats.shape == (N, 9, 16)
    np.testing.assert_array_equal(a.cls, b.cls)
    assert not np.allclose(a.cls, c.cls)
    assert len(a.sequences()) == 12 and all(len(v) == 5 for v in a.seq_index.values())
    assert a.mask.min() >= 0 and a.mask.max() <= 1 and (a.mask.sum((1, 2)) >= 3).all()
    assert ((a.boxes[:, 2] > a.boxes[:, 0]) & (a.boxes[:, 3] > a.boxes[:, 1])).all()
    assert len(set(a.image_ids)) == N          # synthetic image digests unique


def test_class_signal_is_learnable_but_not_trivial():
    """Nearest-class-mean probe on held-out sequences: clearly above chance, below perfect (so reliability work is
    meaningful), and mask-pooled features beat the global descriptor — a designed property of the fixture."""
    accs = []
    for seed in (1, 2):
        d = make_multiview_dataset(n_classes=5, seqs_per_class=10, frames=6, dim=32, seed=seed)
        seqs = sorted(d.seq_index)
        tr = np.array([s in set(seqs[::2]) for s in d.seq_ids])
        m = d.mask.reshape(len(d), -1, 1)
        feats = {"cls": d.cls, "maskpool": (d.patches * m).sum(1) / m.sum(1)}
        r = {}
        for k, f in feats.items():
            mu = np.stack([f[tr & (d.labels == c)].mean(0) for c in range(5)])
            pred = ((f[~tr][:, None] - mu[None]) ** 2).sum(-1).argmin(1)
            r[k] = (pred == d.labels[~tr]).mean()
        accs.append(r)
    for r in accs:
        assert 0.4 < r["cls"] < 0.97, r
        assert r["maskpool"] > r["cls"] - 0.02, r


def test_tracking_scenes_occlusion_and_identity():
    t = make_tracking_scenes(n_scenes=3, T=6, K=3, dim=16, side=8, seed=0, radius=0.25)
    assert t.patches.shape == (3, 6, 64, 16) and t.masks.shape == (3, 6, 3, 8, 8)
    assert (t.visibility <= 1 + 1e-6).all() and (t.visibility >= 0).all()
    assert (t.visibility < 0.999).any(), "scene should contain at least some occlusion"
    # visible masks of different objects never overlap
    assert (t.masks.sum(2) <= 1 + 1e-6).all()
    assert len(np.unique(t.ids)) == t.ids.size


def test_png_dataset_roundtrip(tmp_path):
    items = write_png_dataset(tmp_path, n_classes=2, seqs=2, frames=3)
    assert len(items) == 12 and all((tmp_path / it.path).exists() for it in items)
    assert len({it.path for it in items}) == 12


def test_splits_are_stratified_disjoint_and_deterministic():
    s2c = {f"s{i}": f"c{i % 4}" for i in range(80)}
    p1, p2 = stratified_partition(s2c), stratified_partition(s2c)
    assert p1 == p2 and partition_hash(p1) == partition_hash(p2)
    check_disjoint(p1)
    assert sum(len(v) for v in p1.values()) == 80
    for c in range(4):
        for role in SplitRole:
            assert any(s2c[s] == f"c{c}" for s in p1[role]), (c, role)
    assert partition_hash(stratified_partition(s2c, salt="other")) != partition_hash(p1)


def test_overlap_is_detected():
    with pytest.raises(LeakageError):
        check_disjoint({SplitRole.TRAIN: ["a", "b"], SplitRole.TEST: ["b"]})


def test_indices_for_selects_only_role(tmp_path):
    d = make_multiview_dataset(n_classes=3, seqs_per_class=8, frames=3, dim=8, seed=0)
    parts = stratified_partition({s: str(d.labels[i[0]]) for s, i in d.seq_index.items()})
    tr, te = indices_for(d.seq_ids, parts, SplitRole.TRAIN), indices_for(d.seq_ids, parts, SplitRole.TEST)
    assert len(set(tr) & set(te)) == 0 and len(tr) > len(te) > 0
    assert not (set(np.array(d.seq_ids)[tr]) & set(np.array(d.seq_ids)[te]))


# ----------------------------------------------------------------------------------------- CO3D adapter on a fake tree
def test_co3d_adapter_and_audit_on_fake_tree(tmp_path):
    root = write_fake_co3d(tmp_path / "co3d", seqs=3, frames=6)
    ad = CO3DAdapter(root)
    assert ad.categories == ["apple", "chair"]
    frames = ad.frames("apple")
    assert len(frames) == 18 and all(f.camera is not None for f in frames)
    rep = audit_co3d(root, min_frames_per_sequence=3)
    assert rep.ok and rep.n_sequences == 6 and rep.n_frames == 36 and not rep.issues
    sub = ad.subsample(frames, 3)
    assert len(sub) == 9
    items = ad.image_items(sub, {"apple": 0, "chair": 1})
    assert items[0].label == 0 and items[0].camera is not None and items[0].extra["mask_path"]
    # camera conversion roundtrip: the stored PyTorch3D (R,T) must give a proper rotation
    R = frames[0].camera.R
    assert abs(np.linalg.det(R) - 1) < 1e-6


def test_co3d_audit_flags_missing_files_duplicates_and_bad_poses(tmp_path):
    root = write_fake_co3d(tmp_path / "co3d", categories=("apple",), seqs=2, frames=4)
    (root / "apple" / "100_0_0" / "images" / "frame000001.png").unlink()
    p = root / "apple" / "frame_annotations.jgz"
    ann = json.loads(gzip.open(p, "rt").read())
    ann.append(dict(ann[3]))                               # duplicate frame number
    ann[5]["viewpoint"]["R"] = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]   # not a rotation
    with gzip.open(p, "wt") as f:
        json.dump(ann, f)
    rep = audit_co3d(root, min_frames_per_sequence=2, check_files_per_sequence=4)
    msgs = " | ".join(rep.issues)
    assert not rep.ok
    assert "missing image" in msgs and "duplicate frame" in msgs and "not a rotation" in msgs
    with pytest.raises(DataAuditError):
        rep.raise_if_bad()


def test_co3d_audit_on_empty_or_missing_root(tmp_path):
    assert not audit_co3d(tmp_path / "nope").ok
    (tmp_path / "empty").mkdir()
    assert not audit_co3d(tmp_path / "empty").ok


def test_co3d_items_flow_through_extraction(tmp_path):
    from rhan.encoders import FeatureStoreReader, RandomProjectionAdapter, extract_features
    root = write_fake_co3d(tmp_path / "co3d", seqs=2, frames=4, size=56)
    ad = CO3DAdapter(root)
    frames = [f for c in ad.categories for f in ad.frames(c)]
    items = ad.image_items(frames, {"apple": 0, "chair": 1})
    extract_features(items, root, RandomProjectionAdapter(dim=8, image_size=56), tmp_path / "feat", shard_rows=5)
    rd = FeatureStoreReader(tmp_path / "feat", verify=True)
    assert len(rd) == 16 and {m["label"] for m in rd.all_metas()} == {0, 1}
    assert all(m["source_id"] == "co3d" for m in rd.all_metas())


# ----------------------------------------------------------------------------------------- generic adapters
def test_frame_folder_adapter_with_and_without_poses(tmp_path):
    write_png_dataset(tmp_path / "v", n_classes=1, seqs=2, frames=3)
    root = tmp_path / "v" / "class_0"
    ad = FrameFolderAdapter(root, "vid")
    got = ad.items({"seq_0": 4})
    assert len(got) == 6 and {g.sequence_id for g in got} == {"seq_0", "seq_1"}
    assert all(g.camera is None for g in got)
    R = np.eye(3).tolist()
    (root / "seq_0" / "poses.json").write_text(json.dumps({"frame0000.png": {"R_wc": R, "t_wc": [0, 0, 1]}}))
    got = ad.items({"seq_0": 4})
    assert sum(g.camera is not None for g in got) == 1
    assert [g.label for g in got if g.sequence_id == "seq_0"] == [4, 4, 4]


def test_manifest_adapter(tmp_path):
    lines = [json.dumps({"path": "a.png", "sequence": "s", "frame": 1, "label": 2,
                         "camera": {"R_wc": np.eye(3).tolist(), "t_wc": [0, 0, 2]}}),
             "",
             json.dumps({"path": "b.png", "sequence": "s", "frame": 2})]
    (tmp_path / "m.jsonl").write_text("\n".join(lines))
    it = MultiViewManifestAdapter(tmp_path / "m.jsonl", tmp_path).items()
    assert len(it) == 2 and it[0].camera is not None and it[1].camera is None and it[0].label == 2


def test_co3d_audit_fails_when_every_annotation_file_is_empty(tmp_path):
    """A partial download can leave category folders whose annotation files list nothing; that must not pass as a valid dataset."""
    root = write_fake_co3d(tmp_path / "co3d", categories=("apple", "chair"), seqs=2, frames=4)
    for cat in ("apple", "chair"):
        for name in ("frame_annotations.jgz", "sequence_annotations.jgz"):
            with gzip.open(root / cat / name, "wt") as f:
                json.dump([], f)
    rep = audit_co3d(root, max_sequences=3)
    assert not rep.ok and rep.n_sequences == 0 and rep.n_frames == 0
    assert any("no frames" in i for i in rep.issues)


def test_from_store_without_masks_builds_unsupervised_viewdata():
    """The held-out-category route reads a store with no supervision masks (mask_grids=None); it must not touch the mask bookkeeping."""
    import numpy as np
    from rhan.datasets.viewdata import ViewData

    class Reader:
        encoder_id = "fake"
        def all_metas(self):
            return [{"label": i % 2, "image_sha256": f"h{i}", "sequence_id": f"s{i // 2}", "frame_id": i, "camera": None} for i in range(6)]
        def all(self, name):
            return {"cls": np.ones((6, 4)), "pmean": np.ones((6, 4)), "grid": np.ones((6, 9, 4))}[name]

    vd = ViewData.from_store(Reader(), ["a", "b"], None)
    assert len(vd) == 6 and vd.mask is None and vd.side == 3
