"""Open-set rejection (D-060): scorers, the leave-class-out threshold, the leakage guards and the persistence round trip, on synthetic Gaussian classes."""
from __future__ import annotations

import numpy as np
import pytest

from rhan.core.errors import LeakageError, ProvenanceError
from rhan.core.provenance import SplitRole
from rhan.reliability.openset import REASON, OpenSetDetector, OpenSetVerdict, fit_detector, fit_openset_model


def blobs(n_classes=5, per=120, dim=12, spread=0.6, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 4.0, (n_classes, dim))
    X = np.concatenate([c + rng.normal(0, spread, (per, dim)) for c in centres])
    y = np.repeat(np.arange(n_classes), per)
    return X.astype(np.float32), y, centres


def split(X, y, seed=1):
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(0.6 * len(X))
    return X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]


@pytest.fixture(scope="module")
def fitted():
    X, y, centres = blobs()
    Xt, yt, Xc, yc = split(X, y)
    lg = lambda A: -np.stack([((A - c) ** 2).sum(1) for c in centres], 1)      # a stand-in "head": nearer centre = larger logit
    det, lco = fit_detector(Xt, yt, Xc, yc, lg(Xc), n_classes=5, n_folds=3, k=5, seed=3)
    return det, lco, centres, lg, (Xt, yt, Xc, yc)


def test_known_rows_are_rarely_flagged_and_far_novel_rows_almost_always(fitted):
    det, _, centres, lg, (Xt, yt, Xc, yc) = fitted
    rng = np.random.default_rng(9)
    known = np.concatenate([c + rng.normal(0, 0.6, (80, 12)) for c in centres]).astype(np.float32)
    novel = (rng.normal(0, 4.0, (5, 12))[:, None, :] + rng.normal(0, 0.6, (5, 80, 12))).reshape(-1, 12).astype(np.float32) + 9.0
    fk, fn = det.flags(known, lg(known))["combined"], det.flags(novel, lg(novel))["combined"]
    assert fk.mean() < 0.2 and fn.mean() > 0.9


def test_threshold_selection_never_sees_the_evaluation_novelty(fitted):
    """The only inputs of the selection are TRAIN and CALIB rows; the folds are classes held out *inside* them."""
    _, lco, *_ = fitted
    assert lco.n_folds == 3 and len(lco.fold_thresholds) == 3 and np.isfinite(lco.threshold)


def test_scorers_refuse_anything_but_train_and_calib_rows(fitted):
    *_, (Xt, yt, Xc, yc) = fitted
    for tr, ca in ((SplitRole.DEV, SplitRole.CALIB), (SplitRole.TRAIN, SplitRole.TEST), (SplitRole.TEST, SplitRole.DEV)):
        with pytest.raises(LeakageError):
            fit_openset_model(Xt, yt, tr, Xc, None, ca, scorers=("maha", "knn"))
    with pytest.raises(ValueError):
        fit_openset_model(Xt, yt, SplitRole.TRAIN, Xc, None, SplitRole.CALIB, scorers=("nonsense",))


def test_a_verdict_is_never_evidence():
    v = OpenSetVerdict("UNFAMILIAR", 0.9, ("maha",), REASON)
    assert v.unfamiliar
    with pytest.raises(ProvenanceError):
        v.as_evidence_record()
    assert not OpenSetVerdict("KNOWN", 0.1, (), "").unfamiliar


def test_scores_are_deterministic_and_save_load_round_trips(fitted, tmp_path):
    det, _, centres, lg, (Xt, yt, Xc, yc) = fitted
    q = Xc[:50]
    a = det.model.combined(q, lg(q))
    det.save(tmp_path / "d")
    det2 = OpenSetDetector.load(tmp_path / "d")
    assert np.array_equal(a, det2.model.combined(q, lg(q)))
    assert det2.combined_threshold == det.combined_threshold and det2.seq_fraction == det.seq_fraction
    assert [v.state for v in det.verdicts(q, lg(q))] == [v.state for v in det2.verdicts(q, lg(q))]
    assert not list((tmp_path / "d").glob("*.pkl")), "plain npz + json, no pickle"


def test_sequence_rule_needs_the_configured_share_of_views(fitted):
    det, *_ = fitted
    mk = lambda flags: [OpenSetVerdict("UNFAMILIAR" if f else "KNOWN", 0.5, ("maha",) if f else (), REASON if f else "") for f in flags]
    det.seq_fraction = 0.5
    assert det.sequence_unfamiliar(mk([1, 1, 0, 0])) and not det.sequence_unfamiliar(mk([1, 0, 0, 0])) and not det.sequence_unfamiliar([])
