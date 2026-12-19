"""WP08 tests: report-only encoder bench library and S13 extension stage (blocked encoders recorded)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rhan.core.config import BaseConfig
from rhan.core.log import JsonlLogger
from rhan.core.provenance import SplitRole
from rhan.core.types import ClassSpace
from rhan.datasets import ViewData
from rhan.encoders import RandomProjectionAdapter, benchmark_encoders
from rhan.encoders.bench import _split_rows
from rhan.orchestration.cfg_encoder_bench import EncoderBenchConfig
from rhan.orchestration.configs import DataConfig, RunConfig
from rhan.orchestration.context import RunLayout, StageContext
from rhan.orchestration import stage_encoder_bench as s13
from rhan.encoders import LicenseReviewRequired


def _vd(n=60, C=3, D=8, seed=0):
    rng = np.random.default_rng(seed)
    per = n // C
    labels = np.repeat(np.arange(C), per)
    n = len(labels)
    cls = rng.normal(size=(n, D)).astype(np.float32) + labels[:, None] * 0.8
    # whole sequences per class, 5 rows per sequence
    seqs = [f"s{int(labels[i])}_{i // 5}" for i in range(n)]
    return ViewData(ClassSpace(tuple(f"c{i}" for i in range(C))), cls, cls.copy(), None, 2, labels,
                    seqs, np.arange(n, dtype=np.int64), [None] * n, [f"i{i}" for i in range(n)], None,
                    np.ones(n, np.float32), np.ones(n, np.float32), "synthetic-w8", "random")


def test_benchmark_encoders_reports_promised_metric_names():
    vd, ood = _vd(seed=1), _vd(seed=2)
    a = RandomProjectionAdapter(dim=8, patch=8, image_size=32)
    b = RandomProjectionAdapter(dim=8, patch=4, image_size=32, seed=1)
    out = benchmark_encoders([("enc-a", a), ("enc-b", b)], {"enc-a": (vd, ood), "enc-b": (vd, None)},
                             seed=0, n_boot=10, timings={"enc-a": 12.5, "enc-b": 20.0})
    assert set(out["encoders"]) == {"enc-a", "enc-b"}
    for name, rec in out["encoders"].items():
        for key in ("encoder_id", "patch_size", "image_size", "extraction_seconds_per_1000",
                    "cache_bytes_per_row", "s1_dev_accuracy", "s1_dev_nll"):
            assert key in rec, (name, key)
        assert 0.0 <= rec["s1_dev_accuracy"] <= 1.0
        assert np.isfinite(rec["s1_dev_nll"])
    assert out["encoders"]["enc-a"]["extraction_seconds_per_1000"] == 12.5
    assert "openset_auroc" in out["encoders"]["enc-a"] and "openset_auroc" not in out["encoders"]["enc-b"]
    assert "highest_s1_dev_accuracy_on_this_subsample" in out["comparison"]


def test_bench_split_never_puts_one_sequence_on_both_sides():
    vd = _vd(n=60, C=3, seed=4)
    tr, dv = _split_rows(vd, seed=0)
    seqs = np.asarray(vd.seq_ids)
    tr_seqs, dv_seqs = set(seqs[tr]), set(seqs[dv])
    assert tr_seqs and dv_seqs
    assert tr_seqs.isdisjoint(dv_seqs)
    # every row of a chosen sequence is on the same side and none were dropped
    assert set(tr.tolist()) | set(dv.tolist()) == set(range(len(vd)))
    for s in tr_seqs:
        assert set(tr) >= set(np.where(seqs == s)[0])
    for s in dv_seqs:
        assert set(dv) >= set(np.where(seqs == s)[0])
    # seed changes the partition but keeps it sequence-disjoint
    tr2, dv2 = _split_rows(vd, seed=1)
    assert set(seqs[tr2]).isdisjoint(set(seqs[dv2]))


def _ctx(tmp_path, cfg, data_cfg=None):
    layout = RunLayout(tmp_path / "run")
    s0 = layout.stage_dir("S0")
    s0.mkdir(parents=True)
    layout.write_manifest("S0", {"stage_id": "S0", "status": "DONE", "config_hash": "x", "data_hash": "x", "seed": 1,
                                 "scope": "smoke", "inputs": {}, "outputs": {}})
    return StageContext(layout=layout, stage_id="S13", cfg=cfg,
                        data_cfg=data_cfg or DataConfig(kind="png", n_classes=2, seqs_per_class=2, frames=2,
                                                        encoder_image_size=32, grid=2, extract_batch=4,
                                                        shard_rows=32, store_name="features"),
                        seed=1, scope="smoke", logger=JsonlLogger(None, echo=False))


def test_s13_stage_reports_metrics_and_records_blocked_encoder(tmp_path, monkeypatch):
    orig = s13.build_encoder
    a = RandomProjectionAdapter(dim=8, patch=8, image_size=32)

    def fake_build(kind, cfg):
        if kind == "fake-ok":
            return a
        if kind == "dinov3":
            raise LicenseReviewRequired("DINOv3 licence not acknowledged")
        return orig(kind, cfg)

    monkeypatch.setattr(s13, "build_encoder", fake_build)
    cfg = EncoderBenchConfig(encoders=("fake-ok", "dinov3"), image_size=32, batch_size=4, max_rows=20)
    ctx = _ctx(tmp_path, cfg)
    out = s13.run_s13(ctx)
    assert out.status.value == "DONE"
    assert "fake-ok" in out.metrics["encoders"]
    rec = out.metrics["encoders"]["fake-ok"]
    for key in ("extraction_seconds_per_1000", "cache_bytes_per_row", "s1_dev_accuracy", "s1_dev_nll"):
        assert key in rec, key
    assert "dinov3" in out.metrics["blocked"]
    assert out.invariants["default_encoder_unchanged"] and out.invariants["no_cache_overwrite"] and out.invariants["licence_gated"]
    rep = json.loads((ctx.dir / "encoder_bench.json").read_text(encoding="utf-8"))
    assert "bench" in rep and "blocked" in rep
    assert "open-set AUROC is absent in S13" in " ".join(rep["notes"])


def test_s13_subsample_is_seeded_class_stratified_and_records_counts(tmp_path, monkeypatch):
    a = RandomProjectionAdapter(dim=8, patch=8, image_size=32)
    monkeypatch.setattr(s13, "build_encoder", lambda kind, cfg: a)
    data_cfg = DataConfig(kind="png", n_classes=2, seqs_per_class=3, frames=2,
                          encoder_image_size=32, grid=2, extract_batch=4,
                          shard_rows=32, store_name="features")
    cfg = EncoderBenchConfig(encoders=("fake-ok",), image_size=32, batch_size=4, max_rows=5)
    ctx = _ctx(tmp_path / "a", cfg, data_cfg=data_cfg)
    out = s13.run_s13(ctx)
    rep = json.loads((ctx.dir / "encoder_bench.json").read_text(encoding="utf-8"))
    assert rep["subsample_rows"] == 5
    counts = rep["subsample_rows_per_class"]
    assert set(counts) == {"class_0", "class_1"}
    assert sum(counts.values()) == 5 and min(counts.values()) >= 2
    assert out.metrics["subsample_rows_per_class"] == counts
    # same seed -> same stratified choice; nothing from the head-only slice assumption
    ctx2 = _ctx(tmp_path / "b", cfg, data_cfg=data_cfg)
    s13.run_s13(ctx2)
    rep2 = json.loads((ctx2.dir / "encoder_bench.json").read_text(encoding="utf-8"))
    assert rep2["subsample_rows_per_class"] == counts
    assert rep2["identity_digest"] == rep["identity_digest"]


def test_s13_stage_blocked_when_no_encoder_can_run(tmp_path):
    cfg = EncoderBenchConfig(encoders=("dinov3",), image_size=32, license_acknowledged=False)
    ctx = _ctx(tmp_path, cfg)
    out = s13.run_s13(ctx)
    assert out.status.value == "BLOCKED"
    assert "dinov3" in out.metrics["blocked"]
    assert out.invariants["licence_gated"] is True


def test_default_run_identity_hash_unchanged_wp08():
    assert RunConfig().identity_hash() == "11b15c29bc4016d4"
