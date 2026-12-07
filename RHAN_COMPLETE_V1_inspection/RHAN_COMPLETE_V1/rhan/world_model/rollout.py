"""What-if reasoning over PREDICTED observations (planning support) — strictly separated from evidence.

``hypothetical_record`` wraps a forecast as an EvidenceRecord with ``provenance=PREDICTED``.  Such a record is refused by every
EvidenceLedger and by the production integrator (``allowed_provenance=("OBSERVED",)``); only ``what_if_belief`` — which
builds its own integrator config allowing PREDICTED — will combine it with real records, returns a plain ``SetIntegration`` that is
never written to a ledger, and is named so a caller cannot mistake it for the real belief.

``mc_expected_entropy_reduction`` is a MODEL-BASED quantity: expected decrease of the integrated belief's entropy if the forecast
observation were made, averaged over samples from the predictive distribution.  It is not a Bayesian mutual information (the belief
is an unvalidated score-pooling output) and inherits every error of the forecast; W5 must therefore not trust it blindly
(``planner must not exploit prediction errors``: see active_perception.robust).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.hashing import sha256_bytes
from ..core.provenance import Provenance
from ..core.types import CameraView, EvidenceRecord, ObservationMeta, QualityAssessment, ScoreSet, Uncertainty
from ..evidence import DependenceModel, IntegratorConfig, integrate_set
from ..evidence.integrator import SetIntegration
from ..reliability.metrics import entropy
from .state import PredictedObservation

LogitsFn = Callable[[np.ndarray], np.ndarray]       # feature (D,) or (N,D) -> logits (C,) or (N,C)


def hypothetical_score_record(logits: np.ndarray, label_space_id: str, model_id: str, sequence_id: str, frame_id: int,
                              camera: Optional[CameraView], quality: float, object_id: Optional[str], digest: str,
                              encoder_id: str = "world-model") -> EvidenceRecord:
    """A PREDICTED what-if record carrying given scores. Refused by every ledger and by the production integrator."""
    meta = ObservationMeta("predicted", sequence_id, int(frame_id), digest, "predicted", None, camera,
                           extra={"mask_source": "NONE", "hypothetical": "true"})
    scores = ScoreSet(np.asarray(logits, float), label_space_id, model_id)
    return EvidenceRecord(meta, scores, Uncertainty.from_probs(scores.normalized()), QualityAssessment(quality=float(quality)), None,
                          object_id, Provenance.PREDICTED, "hypothetical record built from a forecast; never evidence", encoder_id)


def hypothetical_record(pred: PredictedObservation, sample: np.ndarray, logits: np.ndarray, label_space_id: str, model_id: str,
                        sequence_id: str, sample_tag: str, camera: Optional[CameraView] = None, encoder_id: str = "world-model") -> EvidenceRecord:
    digest = sha256_bytes(f"predicted|{pred.object_id}|{pred.query_frame}|{sample_tag}|{pred.model_id}".encode())
    return hypothetical_score_record(logits, label_space_id, model_id, sequence_id, pred.query_frame, camera,
                                     float(np.clip(pred.visibility_prob, 0.05, 1.0)), pred.object_id, digest, encoder_id)


def what_if_belief(real: Sequence[EvidenceRecord], hypothetical: Sequence[EvidenceRecord], dependence: DependenceModel,
                   base: IntegratorConfig = IntegratorConfig(), n_classes: Optional[int] = None, features: Optional[Dict[str, np.ndarray]] = None
                   ) -> SetIntegration:
    cfg = dataclasses.replace(base, allowed_provenance=tuple(sorted(set(base.allowed_provenance) | {"PREDICTED"})))
    return integrate_set(list(real) + list(hypothetical), dependence, cfg, n_classes=n_classes, features=features)


def belief_entropy(p: np.ndarray) -> float:
    return float(entropy(np.asarray(p)[None])[0])


def mc_expected_entropy_reduction(real: Sequence[EvidenceRecord], pred: PredictedObservation, logits_fn: LogitsFn, label_space_id: str,
                                  model_id: str, dependence: DependenceModel, sequence_id: str, camera: Optional[CameraView] = None,
                                  n_samples: int = 16, seed: int = 0, base: IntegratorConfig = IntegratorConfig(),
                                  n_classes: Optional[int] = None, real_features: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    H0 = belief_entropy(what_if_belief(real, [], dependence, base, n_classes, real_features).belief) if real else float("nan")
    Hs: List[float] = []
    for s in range(n_samples):
        x = pred.mean + pred.std * rng.standard_normal(pred.mean.shape)
        rec = hypothetical_record(pred, x, logits_fn(x), label_space_id, model_id, sequence_id, f"s{s}", camera)
        feats = None
        if real_features is not None:
            feats = dict(real_features)
            feats[rec.canonical().evidence_id] = x.astype(np.float32)
        Hs.append(belief_entropy(what_if_belief(real, [rec], dependence, base, n_classes, feats).belief))
    Hs_a = np.array(Hs)
    return {"entropy_now": H0, "expected_entropy_after": float(Hs_a.mean()), "eig": float(H0 - Hs_a.mean()), "sd_after": float(Hs_a.std()),
            "n_samples": n_samples, "kind": "model-based-expected-entropy-reduction"}


def realised_entropy_reduction(real: Sequence[EvidenceRecord], observed: EvidenceRecord, dependence: DependenceModel,
                               base: IntegratorConfig = IntegratorConfig(), n_classes: Optional[int] = None) -> float:
    """TRAINING/EVALUATION target: entropy reduction when the REAL next observation is added (uses the true future — never at decision time)."""
    h0 = belief_entropy(integrate_set(list(real), dependence, base, n_classes=n_classes).belief)
    h1 = belief_entropy(integrate_set(list(real) + [observed], dependence, base, n_classes=n_classes).belief)
    return h0 - h1
