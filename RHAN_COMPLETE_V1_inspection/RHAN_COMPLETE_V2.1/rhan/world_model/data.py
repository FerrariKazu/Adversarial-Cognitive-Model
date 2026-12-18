"""Window construction for W4 training/evaluation.

A window = (history of <=H past observations of ONE object, a query camera pose at a LATER frame, the true observation at that frame).
Guarantees (tested): every history frame is strictly earlier than the query frame; the target never appears in its own history;
windows never cross sequences; frame dropout simulates missing frames; construction is deterministic in (seed, rows).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.seed import derive_seed


@dataclass
class Windows:
    hx: np.ndarray          # (W,H,D) history features (zero padded)
    hpose: np.ndarray       # (W,H,7)
    hvis: np.ndarray        # (W,H)
    hdt: np.ndarray         # (W,H) (query_frame - hist_frame)/dt_scale   (>0 always)
    hmask: np.ndarray       # (W,H) bool valid
    qpose: np.ndarray       # (W,7)
    qdt: np.ndarray         # (W,)  (query_frame - last_hist_frame)/dt_scale
    last_x: np.ndarray      # (W,D) most recent history feature
    last_pose: np.ndarray   # (W,7)
    tx: np.ndarray          # (W,D) target feature (the true future observation)
    tvis: np.ndarray        # (W,)
    seq: np.ndarray         # (W,) sequence id (cluster for CIs)
    hist_frames: np.ndarray  # (W,H) raw frame ids (-1 pad) — kept for leakage tests/audit
    query_frame: np.ndarray  # (W,)
    act: Optional[np.ndarray] = None   # (W,A) summed action between the anchor observation and the query (W4-Action; valid for additive actions)

    def __len__(self) -> int:
        return len(self.tx)

    def batch_dict(self) -> Dict[str, np.ndarray]:
        d = {"hx": self.hx, "hpose": self.hpose, "hvis": self.hvis, "hdt": self.hdt, "hmask": self.hmask, "qpose": self.qpose,
             "qdt": self.qdt, "last_x": self.last_x, "last_pose": self.last_pose, "tx": self.tx, "tvis": self.tvis}
        if self.act is not None:
            d["act"] = self.act
        return d

    def subset(self, idx: np.ndarray) -> "Windows":
        kw = {k: (getattr(self, k)[idx] if getattr(self, k) is not None else None) for k in self.__dataclass_fields__}
        return Windows(**kw)


def make_windows(features: np.ndarray, poses: np.ndarray, visibility: np.ndarray, seq_ids: Sequence[str], frame_ids: np.ndarray,
                 rows: np.ndarray, history: int = 4, max_ahead: int = 4, min_history: int = 1, drop_prob: float = 0.0,
                 stride: int = 1, dt_scale: float = 10.0, seed: int = 0, actions: Optional[np.ndarray] = None) -> Windows:
    """Build windows from the given dataset ``rows`` only (so a TRAIN/DEV/TEST role selects its rows and nothing else).

    For each sequence (rows sorted by frame): for each anchor position a (last observed) and each ahead k in 1..max_ahead, the query is
    the observation k positions after a; the history is the last ``history`` observations <= a, each independently dropped with
    ``drop_prob`` (at least ``min_history`` kept, the anchor itself may be dropped = a missing frame)."""
    rng = np.random.default_rng(derive_seed("w4-windows", seed))
    rows = np.asarray(rows)
    by_seq: Dict[str, List[int]] = {}
    for r in rows:
        by_seq.setdefault(str(seq_ids[r]), []).append(int(r))
    D, H = features.shape[1], history
    out: Dict[str, List] = {k: [] for k in ("hx", "hpose", "hvis", "hdt", "hmask", "qpose", "qdt", "last_x", "last_pose", "tx", "tvis",
                                           "seq", "hist_frames", "query_frame", "act")}
    for s in sorted(by_seq):
        rs = sorted(by_seq[s], key=lambda r: frame_ids[r])
        for a in range(min_history - 1, len(rs) - 1, stride):
            for k in range(1, max_ahead + 1):
                q = a + k
                if q >= len(rs):
                    break
                cand = list(range(max(0, a - H + 1), a + 1))
                keep = [c for c in cand if rng.random() >= drop_prob]
                if len(keep) < min_history:
                    keep = cand[-min_history:]
                qf = frame_ids[rs[q]]
                hx = np.zeros((H, D), np.float32); hp = np.zeros((H, 7), np.float32); hv = np.zeros(H, np.float32)
                hd = np.zeros(H, np.float32); hm = np.zeros(H, bool); hf = -np.ones(H, np.int64)
                for j, c in enumerate(keep):
                    r = rs[c]
                    hx[j], hp[j], hv[j], hd[j], hm[j], hf[j] = features[r], poses[r], visibility[r], (qf - frame_ids[r]) / dt_scale, True, frame_ids[r]
                last = rs[keep[-1]]
                out["hx"].append(hx); out["hpose"].append(hp); out["hvis"].append(hv); out["hdt"].append(hd); out["hmask"].append(hm)
                out["qpose"].append(poses[rs[q]]); out["qdt"].append((qf - frame_ids[last]) / dt_scale)
                out["last_x"].append(features[last]); out["last_pose"].append(poses[last])
                out["tx"].append(features[rs[q]]); out["tvis"].append(visibility[rs[q]]); out["seq"].append(s)
                out["hist_frames"].append(hf); out["query_frame"].append(qf)
                if actions is not None:       # net action between the anchor observation and the query (additive camera actions)
                    out["act"].append(np.sum([actions[rs[j]] for j in range(a + 1, q + 1)], axis=0))
    if not out["tx"]:
        raise ValueError("no windows could be built from these rows")
    arr = lambda k, dt=None: np.asarray(out[k], dt) if dt else np.asarray(out[k])
    return Windows(arr("hx"), arr("hpose"), arr("hvis"), arr("hdt"), arr("hmask"), arr("qpose"), arr("qdt", np.float32), arr("last_x"),
                   arr("last_pose"), arr("tx"), arr("tvis"), arr("seq"), arr("hist_frames"), arr("query_frame"),
                   arr("act", np.float32) if actions is not None else None)


def assert_no_future_leakage(w: Windows) -> None:
    """Raise AssertionError if any history frame is not strictly earlier than its query frame."""
    valid = w.hist_frames >= 0
    assert (w.hist_frames[valid] < np.broadcast_to(w.query_frame[:, None], w.hist_frames.shape)[valid]).all(), "future frame in history"
    assert (w.hdt[w.hmask] > 0).all(), "non-positive time gap in history"
