"""Detection evaluation primitives for G5-v2.

Implements the approved S-04 matching rule: predictions are processed in
descending confidence groups, exact ties form one threshold group, and each
group is matched one-to-one against the still-unmatched ground truth by maximum
cardinality first, total IoU second, and canonical identifiers only for residual
ties. AP50 uses the VOC 2010+ all-point convention (S-01) and adds one whole
confidence group per precision/recall step, so it does not depend on candidate
or ground-truth input order.

S-03 empty-ground-truth semantics are enforced here: an evaluated population
with no ground truth is not AP=1.0 or AP=0.0; it raises, and the aggregation
layer excludes GT-free sequences before calling these primitives.

All functions operate on plain Python/numpy data and are exercised by synthetic
fixtures. They do not claim any G5 result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

import numpy as np


class FrameIdentityError(ValueError):
    """Raised when a candidate or ground-truth box lacks a usable frame_id (S-11)."""


class EmptyGroundTruthError(ValueError):
    """Raised when an AP population contains no ground truth (S-03).

    A GT-free sequence is excluded from the AP estimand and, in a confirmatory
    population, is an integrity failure. It is never scored as 1.0 or 0.0.
    """


class EmptyEvaluationPopulationError(ValueError):
    """Raised when an evaluation population contains nothing to evaluate (S-03)."""


class OutputContractError(ValueError):
    """Raised when emitted candidates violate the preregistered output contract."""



@dataclass(frozen=True)
class Box:
    """Axis-aligned box in (x1, y1, x2, y2) normalized coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x1 <= 1.0 and 0.0 <= self.y1 <= 1.0):
            raise ValueError("box origin must be in [0,1]")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("box must have non-negative width/height")
        if self.x2 > 1.0 or self.y2 > 1.0:
            raise ValueError("box extent must be in [0,1]")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @classmethod
    def from_center_size(cls, cx: float, cy: float, w: float, h: float) -> "Box":
        return cls(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "Box":
        return cls(float(x1), float(y1), float(x2), float(y2))

    def to_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def iou(self, other: "Box") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        if union <= 0.0:
            return 0.0
        return float(inter / union)


@dataclass
class DetectionCandidate:
    box: Box
    score: float
    category: Any
    sequence_id: str
    frame_id: str | None = None
    candidate_id: str | None = None
    # F-10 provenance: present on candidates emitted by the provenanced
    # inference path; ``verify_query_provenance`` requires all of them.
    query_slot: int | None = None
    raw_output_sha256: str | None = None
    inference_sha256: str | None = None
    checkpoint_sha256: str | None = None
    config_sha256: str | None = None
    decoder_version: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.score) <= 1.0):
            raise ValueError("score must be in [0,1]")
        if not isinstance(self.box, Box):
            self.box = Box.from_xyxy(*_coerce_box(self.box))
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise FrameIdentityError(
                "sequence_id must be a non-empty string, not "
                f"{self.sequence_id!r}"
            )
        if self.frame_id is not None and (
            not isinstance(self.frame_id, str) or not self.frame_id.strip()
        ):
            raise FrameIdentityError(
                "frame_id must be a non-empty string or None, not "
                f"{self.frame_id!r}"
            )
        if self.candidate_id is not None and (
            not isinstance(self.candidate_id, str) or not self.candidate_id.strip()
        ):
            raise FrameIdentityError(
                "candidate_id must be a non-empty string or None, not "
                f"{self.candidate_id!r}"
            )
        if self.query_slot is not None:
            if not isinstance(self.query_slot, int) or isinstance(self.query_slot, bool):
                raise FrameIdentityError(
                    f"query_slot must be an integer or None, not {self.query_slot!r}"
                )
            if not 0 <= self.query_slot < 64:
                raise FrameIdentityError(
                    f"query_slot must be in 0..63, not {self.query_slot}"
                )
        for name in (
            "raw_output_sha256",
            "inference_sha256",
            "checkpoint_sha256",
            "config_sha256",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
            ):
                raise FrameIdentityError(
                    f"{name} must be a lowercase 64-character hex SHA-256 or None, "
                    f"not {value!r}"
                )
        if self.decoder_version is not None and (
            not isinstance(self.decoder_version, str) or not self.decoder_version.strip()
        ):
            raise FrameIdentityError(
                "decoder_version must be a non-empty string or None, not "
                f"{self.decoder_version!r}"
            )


def _coerce_box(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, Box):
        return value.to_tuple()
    if isinstance(value, (tuple, list, np.ndarray)):
        vals = [float(v) for v in value]
        if len(vals) != 4:
            raise ValueError("box must have 4 values")
        # If given as center-size, caller should use Box.from_center_size; here treat as xyxy.
        return (vals[0], vals[1], vals[2], vals[3])
    raise ValueError("unsupported box type")


@dataclass
class GroundTruth:
    box: Box
    category: Any
    sequence_id: str
    frame_id: str | None = None
    gt_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.box, Box):
            self.box = Box.from_xyxy(*_coerce_box(self.box))
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise FrameIdentityError(
                "sequence_id must be a non-empty string, not "
                f"{self.sequence_id!r}"
            )
        if self.frame_id is not None and (
            not isinstance(self.frame_id, str) or not self.frame_id.strip()
        ):
            raise FrameIdentityError(
                "frame_id must be a non-empty string or None, not "
                f"{self.frame_id!r}"
            )
        if self.gt_id is not None and (
            not isinstance(self.gt_id, str) or not self.gt_id.strip()
        ):
            raise FrameIdentityError(
                "gt_id must be a non-empty string or None, not "
                f"{self.gt_id!r}"
            )


@dataclass
class MatchResult:
    matches: list[tuple[int, int]] = field(default_factory=list)
    pred_is_tp: list[bool] = field(default_factory=list)
    matched_pred_indices: set[int] = field(default_factory=set)
    matched_gt_indices: set[int] = field(default_factory=set)
    iou_matrix: np.ndarray | None = None
    num_ground_truths: int = 0

    @property
    def tp(self) -> int:
        return int(sum(self.pred_is_tp))

    @property
    def fp(self) -> int:
        return int(len(self.pred_is_tp) - self.tp)

    @property
    def fn(self) -> int:
        # Number of ground-truth boxes that received no matching prediction.
        return int(max(0, self.num_ground_truths - len(self.matched_gt_indices)))


def _frame_key(pred_or_gt: Any) -> tuple[str, str]:
    """Return the mandatory ``(sequence_id, frame_id)`` key (S-11).

    There is no sequence-level fallback. A missing, empty or non-string frame
    identity is a hard failure because cross-frame matching would silently
    inflate true positives and corrupt the calibration target.
    """
    sequence_id = getattr(pred_or_gt, "sequence_id", None)
    frame_id = getattr(pred_or_gt, "frame_id", None)
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise FrameIdentityError(
            "sequence_id must be a non-empty string on every detection record; "
            f"got {sequence_id!r}"
        )
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise FrameIdentityError(
            f"frame_id must be a non-empty string on every detection record; "
            f"got {frame_id!r} for sequence {sequence_id!r} (S-11)"
        )
    return (sequence_id, frame_id)


def _canonical_candidate_key(pred: DetectionCandidate) -> tuple:
    """Canonical, input-order-independent key for residual matching ties."""
    return (
        "" if pred.candidate_id is None else str(pred.candidate_id),
        repr(pred.category),
        pred.box.to_tuple(),
        float(pred.score),
        str(pred.sequence_id),
        "" if pred.frame_id is None else str(pred.frame_id),
    )


def _canonical_gt_key(gt: GroundTruth) -> tuple:
    """Canonical, input-order-independent key for residual matching ties."""
    return (
        "" if gt.gt_id is None else str(gt.gt_id),
        repr(gt.category),
        gt.box.to_tuple(),
        str(gt.sequence_id),
        "" if gt.frame_id is None else str(gt.frame_id),
    )


def _score_groups(
    predictions: Sequence[DetectionCandidate],
    indices: Sequence[int],
) -> list[list[int]]:
    """Group indices by exactly equal confidence, highest group first.

    Inside a group the order is canonical, never the caller's list order. Two
    distinct confidence levels are never merged or reordered.
    """
    ordered = sorted(
        indices,
        key=lambda i: (-float(predictions[i].score), _canonical_candidate_key(predictions[i])),
    )
    groups: list[list[int]] = []
    for index in ordered:
        if groups and predictions[groups[-1][0]].score == predictions[index].score:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _max_cardinality(adjacency: dict[int, list[int]]) -> int:
    """Maximum bipartite cardinality by augmenting paths (Kuhn)."""
    match_gt: dict[int, int] = {}

    def augment(pred_index: int, seen: set[int]) -> bool:
        for gt_index in adjacency[pred_index]:
            if gt_index in seen:
                continue
            seen.add(gt_index)
            if gt_index not in match_gt or augment(match_gt[gt_index], seen):
                match_gt[gt_index] = pred_index
                return True
        return False

    cardinality = 0
    for pred_index in sorted(adjacency):
        if augment(pred_index, set()):
            cardinality += 1
    return cardinality


def _min_cost_matching(
    pred_indices: Sequence[int],
    gt_indices: Sequence[int],
    edge_costs: dict[tuple[int, int], tuple[Fraction, int]],
    cardinality: int,
) -> list[tuple[int, int]]:
    """Lexicographic min-cost flow: cardinality fixed, then IoU, then tie mask.

    Costs are tuples ``(-total_iou, canonical_tie_mask)`` and are compared
    lexicographically. The tie mask is a sum of distinct powers of two, one per
    canonically ordered valid edge, so different matchings have different masks
    and the final assignment is deterministic without perturbing IoU.
    """
    if cardinality <= 0:
        return []
    source = -1
    sink = -2
    # Prediction and ground-truth indices are independent namespaces; offset the
    # ground-truth nodes so a prediction index and a GT index never collide.
    pred_node = {pred_index: index for index, pred_index in enumerate(pred_indices)}
    gt_node = {
        gt_index: len(pred_indices) + index
        for index, gt_index in enumerate(gt_indices)
    }
    nodes = [source, sink, *pred_node.values(), *gt_node.values()]
    graph: dict[int, list[list[Any]]] = {node: [] for node in nodes}

    def add_edge(u: int, v: int, cost: tuple[Fraction, int]) -> None:
        graph[u].append([v, len(graph[v]), 1, cost])
        graph[v].append([u, len(graph[u]) - 1, 0, (-cost[0], -cost[1])])

    for pred_index in pred_indices:
        add_edge(source, pred_node[pred_index], (Fraction(0), 0))
    for gt_index in gt_indices:
        add_edge(gt_node[gt_index], sink, (Fraction(0), 0))
    for (pred_index, gt_index), cost in edge_costs.items():
        add_edge(pred_node[pred_index], gt_node[gt_index], cost)

    for _ in range(cardinality):
        distance: dict[int, tuple[Fraction, int]] = {source: (Fraction(0), 0)}
        previous: dict[int, tuple[int, int]] = {}
        for _ in range(len(nodes) - 1):
            updated = False
            for u in nodes:
                if u not in distance:
                    continue
                du = distance[u]
                for edge_index, edge in enumerate(graph[u]):
                    if edge[2] <= 0:
                        continue
                    candidate = (du[0] + edge[3][0], du[1] + edge[3][1])
                    v = edge[0]
                    if v not in distance or candidate < distance[v]:
                        distance[v] = candidate
                        previous[v] = (u, edge_index)
                        updated = True
            if not updated:
                break
        if sink not in distance:
            raise RuntimeError("matching flow could not reach the declared cardinality")
        node = sink
        while node != source:
            u, edge_index = previous[node]
            edge = graph[u][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = u

    reverse_gt_node = {node: gt_index for gt_index, node in gt_node.items()}
    matched: list[tuple[int, int]] = []
    for pred_index in pred_indices:
        for edge in graph[pred_node[pred_index]]:
            gt_index = reverse_gt_node.get(edge[0])
            if gt_index is not None and edge[2] == 0:
                matched.append((pred_index, gt_index))
    return sorted(matched)


def _match_group(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    pred_indices: Sequence[int],
    gt_indices: Sequence[int],
    *,
    iou_threshold: float,
    class_aware: bool,
) -> list[tuple[int, int]]:
    """Optimal one-to-one assignment for one exact-confidence group."""
    edges: list[tuple[int, int, float]] = []
    for pred_index in pred_indices:
        for gt_index in gt_indices:
            if class_aware and predictions[pred_index].category != ground_truths[gt_index].category:
                continue
            iou = predictions[pred_index].box.iou(ground_truths[gt_index].box)
            if iou >= iou_threshold:
                edges.append((pred_index, gt_index, iou))
    if not edges:
        return []
    if len(edges) == 1:
        return [(edges[0][0], edges[0][1])]

    ordered_edges = sorted(
        edges,
        key=lambda e: (
            _canonical_candidate_key(predictions[e[0]]),
            _canonical_gt_key(ground_truths[e[1]]),
        ),
    )
    edge_costs: dict[tuple[int, int], tuple[Fraction, int]] = {}
    adjacency: dict[int, list[int]] = {i: [] for i in pred_indices}
    for rank, (pred_index, gt_index, iou) in enumerate(ordered_edges):
        edge_costs[(pred_index, gt_index)] = (
            -Fraction(iou),
            # Superincreasing weight: the highest-priority canonical edge (rank 0) has
            # a magnitude larger than the sum of all lower-priority edges, so that
            # including it dominates the residual tie-break without perturbing IoU.
            # Negative because the flow minimises cost (cardinality/IoU already fixed).
            -(1 << (len(ordered_edges) - 1 - rank)),
        )
        adjacency[pred_index].append(gt_index)
    cardinality = _max_cardinality(adjacency)
    return _min_cost_matching(pred_indices, gt_indices, edge_costs, cardinality)


def match_detections(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
) -> MatchResult:
    """Deterministic one-to-one matching under the approved S-04 rule.

    Predictions are processed in descending confidence groups. A group is
    matched as a whole: maximum cardinality first, total IoU second, canonical
    identifiers only for residual ties. Higher-confidence groups consume ground
    truth before lower-confidence groups, preserving the confidence ranking that
    AP is meant to measure. No positional or IoU-first global ordering is used.
    """
    preds = list(predictions)
    gts = list(ground_truths)
    result = MatchResult(pred_is_tp=[False] * len(preds), num_ground_truths=len(gts))

    frame_keys: list[tuple[str, str]] = []
    for record in [*preds, *gts]:
        key = _frame_key(record)
        if key not in frame_keys:
            frame_keys.append(key)

    all_matches: list[tuple[int, int]] = []
    for frame_key in sorted(frame_keys):
        pred_indices = [i for i, p in enumerate(preds) if _frame_key(p) == frame_key]
        gt_indices = [j for j, g in enumerate(gts) if _frame_key(g) == frame_key]
        available = set(gt_indices)
        for group in _score_groups(preds, pred_indices):
            group_matches = _match_group(
                preds,
                gts,
                group,
                sorted(available),
                iou_threshold=iou_threshold,
                class_aware=class_aware,
            )
            for pred_index, gt_index in group_matches:
                if pred_index in result.matched_pred_indices or gt_index not in available:
                    raise RuntimeError("matching implementation returned a conflicting assignment")
                all_matches.append((pred_index, gt_index))
                result.pred_is_tp[pred_index] = True
                result.matched_pred_indices.add(pred_index)
                result.matched_gt_indices.add(gt_index)
                available.discard(gt_index)

    result.matches = all_matches
    return result


def _num_gt(ground_truths: Sequence[GroundTruth], class_aware: bool, category: Any = None) -> int:
    if category is None:
        return len(ground_truths)
    return sum(1 for g in ground_truths if (not class_aware or g.category == category))


def ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    strict: bool = False,
) -> float:
    """AP at IoU 0.5 over one population, VOC 2010+ all-point (S-01).

    Predictions are ranked in descending confidence groups. A tied-score group
    enters the curve at one threshold, so AP depends only on the multiset of
    (score, correctness) outcomes and not on input order. Matching follows S-04.

    A population with no ground truth raises :class:`EmptyGroundTruthError`.
    It is not scored as a vacuous 1.0 or as 0.0; the aggregation layer excludes
    GT-free sequences before calling this function (S-03).
    """
    preds = list(predictions)
    gts = list(ground_truths)
    if not gts:
        raise EmptyGroundTruthError(
            "AP is undefined for a ground-truth-free population; exclude the "
            "sequence (S-03) instead of scoring it"
        )
    if strict:
        gt_sequences = {g.sequence_id for g in gts}
        gt_free = sorted(
            {p.sequence_id for p in preds if p.sequence_id not in gt_sequences},
            key=repr,
        )
        if gt_free:
            raise EmptyGroundTruthError(
                "strict AP evaluation refuses a population containing entirely "
                f"GT-free sequences {gt_free}; exclude and report them instead "
                "(S-03)"
            )

    match = match_detections(preds, gts, iou_threshold=iou_threshold, class_aware=class_aware)

    categories: list[Any] = (
        sorted({g.category for g in gts}, key=repr) if class_aware else [None]
    )

    aps: list[float] = []
    for cat in categories:
        if class_aware:
            cat_preds_idx = [i for i, p in enumerate(preds) if p.category == cat]
            cat_gts = [g for g in gts if g.category == cat]
        else:
            cat_preds_idx = list(range(len(preds)))
            cat_gts = gts
        n_gt = len(cat_gts)
        if n_gt == 0:
            continue
        tp_cum = 0
        fp_cum = 0
        precisions: list[float] = []
        recalls: list[float] = []
        for group in _score_groups(preds, cat_preds_idx):
            group_tp = sum(1 for i in group if match.pred_is_tp[i])
            tp_cum += group_tp
            fp_cum += len(group) - group_tp
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / n_gt)
        if not recalls:
            aps.append(0.0)
            continue
        # Make precision monotonically decreasing from right to left.
        for k in range(len(precisions) - 2, -1, -1):
            if precisions[k] < precisions[k + 1]:
                precisions[k] = precisions[k + 1]
        # All-point integration.
        ap = 0.0
        prev_recall = 0.0
        for precision, recall in zip(precisions, recalls):
            if recall > prev_recall:
                ap += (recall - prev_recall) * precision
                prev_recall = recall
        aps.append(float(ap))

    if not aps:
        raise EmptyGroundTruthError(
            "AP is undefined: no category in the population has ground truth"
        )
    return float(np.mean(aps))


def sequence_ap50(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
    strict: bool = False,
) -> dict[Any, float]:
    """Compute AP50 per sequence that has ground truth.

    Entirely GT-free sequences are excluded (S-03); they are not returned with a
    vacuous 1.0 or 0.0. Their identifiers can be obtained with
    :func:`ground_truth_free_sequences` and must be zero in a confirmatory
    population.
    """
    if strict:
        gt_sequences = {g.sequence_id for g in ground_truths}
        gt_free = sorted(
            {p.sequence_id for p in predictions if p.sequence_id not in gt_sequences},
            key=repr,
        )
        if gt_free:
            raise EmptyGroundTruthError(
                "strict sequence AP refuses GT-free sequences "
                f"{gt_free}; exclude and report them instead (S-03)"
            )
    ground_truth_sequences = sorted({g.sequence_id for g in ground_truths}, key=repr)
    out: dict[Any, float] = {}
    for sequence_id in ground_truth_sequences:
        sp = [p for p in predictions if p.sequence_id == sequence_id]
        sg = [g for g in ground_truths if g.sequence_id == sequence_id]
        if not sg:
            continue
        out[sequence_id] = ap50(
            sp, sg, iou_threshold=iou_threshold, class_aware=class_aware, strict=strict
        )
    return out


def ground_truth_free_sequences(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
) -> list[str]:
    """Sequence identifiers with emitted candidates but no ground truth (S-03)."""
    with_gt = {g.sequence_id for g in ground_truths}
    with_pred = {p.sequence_id for p in predictions}
    return sorted(
        {str(sequence_id) for sequence_id in (with_pred - with_gt)},
    )


def estimate_prior(
    predictions: Sequence[DetectionCandidate],
    ground_truths: Sequence[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_aware: bool = True,
) -> float:
    """Marginal detection rate = fraction of emitted candidates that are TP.

    Used as the prior-only Brier baseline constant probability. Must be estimated
    on a non-test source (validation) without test leakage.
    """
    preds = list(predictions)
    if not preds:
        return 0.0
    match = match_detections(preds, ground_truths, iou_threshold=iou_threshold, class_aware=class_aware)
    tp = sum(1 for v in match.pred_is_tp if v)
    return float(tp / len(preds))