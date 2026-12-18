"""Provenance and reliability vocabulary.

``Provenance`` is the programmatic separation between what was seen and what was imagined:

OBSERVED  — produced by a sensor/dataset image whose bytes are hashed in the ledger.
INFERRED  — derived from OBSERVED data by a deterministic or learned estimator (scores, belief).
PREDICTED — output of a world-model/forecaster about something not observed.
SIMULATED — output of a simulator (including interventions run in the CEE testbed).

Only OBSERVED records may enter the real-evidence ledger.  SIMULATED records may enter a ledger
that was *constructed* with ``allowed={SIMULATED}`` (the CEE testbed ledger).  PREDICTED and INFERRED
records never enter an evidence ledger.
"""
from __future__ import annotations

from enum import Enum


class Provenance(str, Enum):
    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    PREDICTED = "PREDICTED"
    SIMULATED = "SIMULATED"


class ReliabilityStatus(str, Enum):
    """Whether a reliability claim has passed a predefined experiment."""

    NONE = "NONE"              # no reliability claim made
    UNVALIDATED = "UNVALIDATED"  # an estimator exists, its criteria have not passed
    VALIDATED = "VALIDATED"    # a ReliabilityCertificate with passed=True backs it

    @staticmethod
    def weakest(*statuses: "ReliabilityStatus") -> "ReliabilityStatus":
        order = {ReliabilityStatus.NONE: 0, ReliabilityStatus.UNVALIDATED: 1, ReliabilityStatus.VALIDATED: 2}
        if not statuses:
            return ReliabilityStatus.NONE
        return min(statuses, key=lambda s: order[s])


class ScoreKind(str, Enum):
    RAW_LOGITS = "RAW_LOGITS"
    NORMALIZED = "NORMALIZED"      # softmax of raw logits at T=1: a normalised score, NOT a calibrated probability
    CALIBRATED = "CALIBRATED"      # output of a calibrator; "calibrated" only if its certificate passed


class MaskSource(str, Enum):
    NONE = "NONE"
    PREDICTED = "PREDICTED"                    # produced by the learned mask head at inference
    GROUND_TRUTH_ORACLE = "GROUND_TRUTH_ORACLE"  # dataset annotation: oracle ablation / training supervision only


class SplitRole(str, Enum):
    TRAIN = "train"
    DEV = "dev"          # model selection, threshold derivation, power analysis
    CALIB = "calib"      # calibration/certification fitting (used once)
    TEST = "test"        # sealed final evaluation


class Decision(str, Enum):
    ACCEPT = "ACCEPT"
    RETAIN = "RETAIN"
    REVISE = "REVISE"
    REQUEST_EVIDENCE = "REQUEST_EVIDENCE"
    ABSTAIN = "ABSTAIN"
