"""Scientific gates G0-G10: machine-checkable decision rules, a sealed-test vault, and honest verdicts.

Principles (each enforced in code and tested):

* A gate is a FROZEN SPEC (criteria written as data) plus a report.  Thresholds and the minimum number of clusters are ``None`` until they are
  derived on DEV (``derive_*`` / ``GateSpec.freeze``) or preregistered by the user; the specs shipped here contain NO numbers.  A spec with a
  missing threshold, minimum cluster count or derivation is not frozen and its verdict is BLOCKED.  There is therefore no default that could
  be tuned to make a gate pass.
* Verdicts use confidence intervals that resample whole sequences.  PASS needs every invariant to hold AND, for every criterion, the
  conservative CI bound on the right side of the threshold.  FAIL: an invariant is violated or a criterion's CI lies wholly on the wrong
  side.  INCONCLUSIVE: anything between, or fewer clusters than the power analysis asked for.  BLOCKED: spec not frozen, metric/invariant
  not supplied, or (final-test scope) an open blocker makes a real-data verdict impossible.
* The sealed TEST partition is reachable only through ``PartitionVault.look``: the spec must have been frozen and recorded BEFORE the look,
  there is one look per gate, and every look is in a hash-chained, resumable ledger.  A final-test report needs the look token of its own spec.
  Anything evaluated on other data is scope 'development' or 'smoke' and ``counts_as_evidence`` is False.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import secrets
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.errors import ConfigError, GateError
from ..core.hashing import sha256_obj
from ..ledger.events import EventLog
from ..ledger.ledger import LedgerAnchor
from .stats import CI, required_clusters_for_paired_difference

SCOPES = ("final-test", "development", "smoke")
DERIVATION_PREFIXES = ("dev-derived:", "preregistered:")


class GateStatus(str, Enum):
    NOT_RUN = "NOT_RUN"
    BLOCKED = "BLOCKED"
    INCONCLUSIVE = "INCONCLUSIVE"
    FAIL = "FAIL"
    PASS = "PASS"


@dataclass(frozen=True)
class GateCriterion:
    metric: str
    op: str                              # ">=" (CI lower bound must be >= threshold) | "<=" (CI upper bound must be <= threshold)
    threshold: Optional[float] = None    # None = not derived / preregistered
    description: str = ""

    def __post_init__(self):
        if self.op not in (">=", "<="):
            raise ConfigError(f"bad op {self.op!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {"metric": self.metric, "op": self.op, "threshold": self.threshold, "description": self.description}


@dataclass(frozen=True)
class GateSpec:
    gate_id: str
    title: str
    subsystem: str
    criteria: Tuple[GateCriterion, ...] = ()
    invariants: Tuple[str, ...] = ()
    min_clusters: Optional[int] = None          # from the power analysis on DEV
    derivation: str = "UNSPECIFIED"             # "dev-derived:<id>" | "preregistered:<id>"
    requires: Tuple[str, ...] = ()              # blocker ids whose resolution a real-data verdict needs (BLOCKERS.md)
    comparison: str = ""                        # what is compared with what, under which equal conditions

    def missing(self) -> Tuple[str, ...]:
        out = [f"threshold for {c.metric!r}" for c in self.criteria if c.threshold is None or not math.isfinite(c.threshold)]
        if self.criteria and self.min_clusters is None:
            out.append("min_clusters (power analysis)")
        if self.criteria and not self.derivation.startswith(DERIVATION_PREFIXES):
            out.append("derivation (dev-derived:<id> or preregistered:<id>)")
        return tuple(out)

    @property
    def is_frozen(self) -> bool:
        return not self.missing()

    def to_dict(self) -> Dict[str, Any]:
        return {"gate_id": self.gate_id, "title": self.title, "subsystem": self.subsystem, "criteria": [c.to_dict() for c in self.criteria],
                "invariants": list(self.invariants), "min_clusters": self.min_clusters, "derivation": self.derivation,
                "requires": list(self.requires), "comparison": self.comparison}

    def hash(self) -> str:
        return sha256_obj(self.to_dict())[:32]

    def freeze(self, thresholds: Mapping[str, float], min_clusters: int, derivation: str) -> "GateSpec":
        """Return a frozen copy with numbers supplied by the caller (derived on DEV or preregistered).  Every criterion needs one."""
        names = {c.metric for c in self.criteria}
        if set(thresholds) != names:
            raise ConfigError(f"{self.gate_id}: thresholds must be given for exactly {sorted(names)}, got {sorted(thresholds)}")
        if not derivation.startswith(DERIVATION_PREFIXES):
            raise ConfigError("derivation must start with 'dev-derived:' or 'preregistered:'")
        for metric, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ConfigError(f"{self.gate_id}: the threshold for {metric!r} must be a finite number, got {value!r}")
        if isinstance(min_clusters, bool) or not isinstance(min_clusters, int) or min_clusters < 2:
            raise ConfigError(f"{self.gate_id}: min_clusters must be an integer >= 2, got {min_clusters!r}")
        crit = tuple(replace(c, threshold=float(thresholds[c.metric])) for c in self.criteria)
        return replace(self, criteria=crit, min_clusters=int(min_clusters), derivation=derivation)


@dataclass(frozen=True)
class LookToken:
    gate_id: str
    spec_hash: str
    partition_hash: str
    test_ids: Tuple[str, ...]
    look_index: int


@dataclass(frozen=True)
class GateReport:
    gate_id: str
    spec_hash: str
    status: GateStatus
    scope: str
    counts_as_evidence: bool
    data_id: str
    n_clusters: int
    criteria: Tuple[Dict[str, Any], ...]
    invariants: Dict[str, Optional[bool]]
    reasons: Tuple[str, ...]
    open_blockers: Tuple[str, ...]
    evaluated_at: str
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["status"] = self.status.value
        d["criteria"], d["reasons"] = list(self.criteria), list(self.reasons)
        d["open_blockers"], d["notes"] = list(self.open_blockers), list(self.notes)
        return d

    def digest(self) -> str:
        return sha256_obj({k: v for k, v in self.to_dict().items() if k != "evaluated_at"})[:24]


def _as_ci(x: Union[CI, float, int, bool]) -> CI:
    if isinstance(x, CI):
        return x
    v = float(x)
    return CI(v, v, v, 0, 1.0)


def evaluate_gate(spec: GateSpec, metrics: Mapping[str, Union[CI, float]], invariants: Mapping[str, bool], *, n_clusters: int,
                  scope: str = "development", data_id: str = "", token: Optional[LookToken] = None, open_blockers: Sequence[str] = (),
                  now: Optional[str] = None, declared_resolved: Sequence[str] = ()) -> GateReport:
    """Apply a gate spec to measured metrics and invariants.  Pure function of its arguments (apart from the timestamp).

    ``declared_resolved`` are the blockers the operator said are resolved: they are not in ``open_blockers``, and the report says so (a verdict that
    depends on somebody's word must carry that word)."""
    if scope not in SCOPES:
        raise ConfigError(f"scope must be one of {SCOPES}")
    if scope == "final-test":
        if token is None or token.gate_id != spec.gate_id or token.spec_hash != spec.hash():
            raise GateError(f"{spec.gate_id}: a final-test report needs the vault look token issued for exactly this frozen spec")
    elif token is not None:
        raise GateError("a look token belongs to a final-test evaluation; do not attach it to development/smoke data")
    when = now or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    inv = {k: (None if k not in invariants else bool(invariants[k])) for k in spec.invariants}
    rows: List[Dict[str, Any]] = []
    blockers = tuple(sorted(set(spec.requires) & set(open_blockers))) if scope == "final-test" else ()
    reasons: List[str] = []
    notes: List[str] = []
    if scope != "final-test":
        notes.append(f"scope={scope}: not evidence about the research question (counts_as_evidence=False)")
    if declared_resolved:
        notes.append("blockers declared resolved by the operator (NOT verified by this tool): " + ", ".join(sorted(set(declared_resolved))))
    blocked = False
    if not spec.is_frozen:
        blocked = True
        reasons.append("spec not frozen: " + "; ".join(spec.missing()))
    if blockers:
        blocked = True
        reasons.append("open blockers prevent a real-data verdict: " + ", ".join(blockers))
    missing_inv = [k for k, v in inv.items() if v is None]
    if missing_inv:
        blocked = True
        reasons.append("invariants not evaluated: " + ", ".join(missing_inv))
    violated = [k for k, v in inv.items() if v is False]
    verdicts = []
    for c in spec.criteria:
        if c.metric not in metrics:
            blocked = True
            reasons.append(f"metric {c.metric!r} not supplied")
            rows.append({**c.to_dict(), "ci": None, "result": "missing"})
            continue
        ci = _as_ci(metrics[c.metric])
        if c.threshold is None or not math.isfinite(c.threshold):
            rows.append({**c.to_dict(), "ci": ci.to_dict(), "result": "no-threshold"})
            continue
        if c.op == ">=":
            res = "met" if ci.lo >= c.threshold else "violated" if ci.hi < c.threshold else "straddles"
        else:
            res = "met" if ci.hi <= c.threshold else "violated" if ci.lo > c.threshold else "straddles"
        verdicts.append(res)
        rows.append({**c.to_dict(), "ci": ci.to_dict(), "result": res})
    if blocked:
        status = GateStatus.BLOCKED
    elif violated:
        status = GateStatus.FAIL
        reasons.append("invariant violated: " + ", ".join(violated))
    elif spec.min_clusters is not None and spec.criteria and n_clusters < spec.min_clusters:
        status = GateStatus.INCONCLUSIVE
        reasons.append(f"underpowered: {n_clusters} clusters < {spec.min_clusters} required by the power analysis")
    elif "violated" in verdicts:
        status = GateStatus.FAIL
        reasons.append("criteria violated: " + ", ".join(r["metric"] for r in rows if r["result"] == "violated"))
    elif "straddles" in verdicts:
        status = GateStatus.INCONCLUSIVE
        reasons.append("confidence interval straddles the threshold for: " + ", ".join(r["metric"] for r in rows if r["result"] == "straddles"))
    else:
        status = GateStatus.PASS
        reasons.append("all invariants hold and every criterion's conservative CI bound is on the right side of its frozen threshold")
    if violated and status == GateStatus.BLOCKED:
        reasons.append("(also) invariant violated: " + ", ".join(violated))
    counts = scope == "final-test" and status in (GateStatus.PASS, GateStatus.FAIL)
    return GateReport(spec.gate_id, spec.hash(), status, scope, counts, data_id, int(n_clusters), tuple(rows), inv, tuple(reasons), blockers, when,
                      tuple(notes))


# ------------------------------------------------------------------------------------------------------------------ sealed test partition
def _stamp() -> Dict[str, str]:
    """When and which occurrence: two ledgers recording the same look at different times have different head hashes, so a vault that was deleted and
    re-created can be told apart from the original by the head hash recorded at the first look."""
    return {"at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "nonce": secrets.token_hex(8)}


class PartitionVault:
    """Holds the TEST sequence ids.  ``freeze`` records a spec's hash; ``look`` then releases the ids once per gate.  State lives in an
    ``EventLog`` so it survives session resets: reopening the vault on the same log replays freezes and looks."""

    def __init__(self, test_ids: Sequence[str], partition_hash: str, log: EventLog):
        self._ids = tuple(sorted(str(i) for i in test_ids))
        self.partition_hash, self._log = partition_hash, log
        self._frozen: Dict[str, str] = {}
        self._looks: Dict[str, int] = {}
        if len(log):                                   # fail closed: a ledger that does not verify cannot be trusted to say a look was NOT taken
            anchor_file = getattr(log, "anchor_path", None)
            anchor = LedgerAnchor.from_dict(json.loads(Path(anchor_file).read_text())) if anchor_file is not None and Path(anchor_file).exists() else None
            rep = log.verify(anchor=anchor)
            if not rep.ok:
                raise GateError(f"the vault ledger fails verification ({rep.issues[:2]}): the record of looks and freezes cannot be trusted; nothing was released")
        opened = [e for e in log.events("vault_open")]
        if not opened:
            log.append_event("vault_open", {"partition_hash": partition_hash, "n_test": len(self._ids), "ids_digest": sha256_obj(list(self._ids))[:24], **_stamp()})
        else:
            if opened[0]["partition_hash"] != partition_hash or opened[0]["ids_digest"] != sha256_obj(list(self._ids))[:24]:
                raise GateError("this look ledger belongs to a different test partition")
            for e in log.events():
                if e["event"] == "gate_frozen":
                    self._frozen[e["gate_id"]] = e["spec_hash"]
                elif e["event"] == "gate_look":
                    self._looks[e["gate_id"]] = int(e["look_index"])

    def looked(self, gate_id: str) -> bool:
        return gate_id in self._looks

    def state(self) -> Dict[str, Any]:
        """Length and head hash of the ledger: record them OUTSIDE the run directory and a later truncation or re-chaining of the ledger is detectable."""
        return {"records": len(self._log), "head": self._log.head, "looked_gates": sorted(self._looks)}

    def is_frozen(self, spec: GateSpec) -> bool:
        """True iff exactly this spec (by hash) was frozen in the vault before."""
        return self._frozen.get(spec.gate_id) == spec.hash()

    def freeze(self, spec: GateSpec, who: str = "unknown") -> str:
        if not spec.is_frozen:
            raise GateError(f"{spec.gate_id}: cannot freeze a spec that is incomplete: {'; '.join(spec.missing())}")
        if self.looked(spec.gate_id):
            raise GateError(f"{spec.gate_id}: the test partition was already looked at for this gate; a later freeze proves nothing")
        h = spec.hash()
        self._log.append_event("gate_frozen", {"gate_id": spec.gate_id, "spec_hash": h, "who": who, **_stamp()})
        self._frozen[spec.gate_id] = h
        return h

    def look(self, spec: GateSpec, *, who: str = "unknown", purpose: str = "") -> LookToken:
        h = spec.hash()
        if self._frozen.get(spec.gate_id) != h:
            raise GateError(f"{spec.gate_id}: this exact spec was not frozen in the vault before the look (freeze it first; editing a spec changes its hash)")
        if self.looked(spec.gate_id):
            raise GateError(f"{spec.gate_id}: the test partition has already been looked at for this gate (one look per gate)")
        idx = len(self._looks)
        self._log.append_event("gate_look", {"gate_id": spec.gate_id, "spec_hash": h, "look_index": idx, "who": who, "purpose": purpose, **_stamp()})
        self._looks[spec.gate_id] = idx
        return LookToken(spec.gate_id, h, self.partition_hash, self._ids, idx)


# ------------------------------------------------------------------------------------------------------------------ power analysis
@dataclass(frozen=True)
class PowerPlan:
    min_clusters: int
    min_effect: float
    sd_cluster_mean_diff: float
    alpha: float
    power: float
    n_dev_clusters: int
    method: str = "two-sided z on cluster-mean paired differences (normal approximation); sd estimated on DEV"


def plan_paired_power(diffs_dev: np.ndarray, clusters_dev: Sequence, min_effect: float, alpha: float = 0.05, power: float = 0.8) -> PowerPlan:
    """Clusters needed on TEST to detect a paired mean difference of ``min_effect`` given the DEV spread.  ``min_effect`` is a scientific
    choice (the smallest difference worth claiming) and must come from the user; it is a required argument."""
    d = np.asarray(diffs_dev, float)
    uniq, inv = np.unique(np.asarray(clusters_dev).astype(str), return_inverse=True)
    gm = np.bincount(inv, weights=d, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))
    sd = float(gm.std(ddof=1)) if len(gm) > 1 else float(d.std())
    n = required_clusters_for_paired_difference(d, clusters_dev, min_effect, alpha, power)
    return PowerPlan(int(n), float(min_effect), sd, alpha, power, len(uniq))


def minimum_detectable_effect(diffs_dev: np.ndarray, clusters_dev: Sequence, n_test_clusters: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest paired mean difference detectable with ``n_test_clusters`` clusters at the given alpha/power (DEV spread)."""
    from scipy.stats import norm
    d = np.asarray(diffs_dev, float)
    uniq, inv = np.unique(np.asarray(clusters_dev).astype(str), return_inverse=True)
    gm = np.bincount(inv, weights=d, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))
    sd = float(gm.std(ddof=1)) if len(gm) > 1 else float(d.std())
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / math.sqrt(max(n_test_clusters, 1)))


# ------------------------------------------------------------------------------------------------------------------ the gate templates
def _c(metric: str, op: str, desc: str) -> GateCriterion:
    return GateCriterion(metric, op, None, desc)


def default_gate_specs() -> Dict[str, GateSpec]:
    """The G0-G10 templates: criteria and invariants are written down; every number is left unset (None) on purpose."""
    S = GateSpec
    return {s.gate_id: s for s in (
        S("G0", "Data, splits, rights and leakage", "datasets/storage",
          invariants=("audit_passed", "splits_sequence_disjoint", "partition_hash_recorded", "no_oracle_masks_in_production",
                      "raw_images_never_uploaded", "derived_upload_rights_reviewed"),
          requires=("B-003", "B-004"), comparison="structural checks on the real dataset layout, splits and licence status; no statistics"),
        S("G1", "W0 frozen encoder and feature cache", "encoders",
          criteria=(_c("stage0a_feature_parity_abs_diff", "<=", "frozen-feature parity with the Stage 0A extraction on the same images"),),
          invariants=("encoder_revision_pinned", "weights_sha256_recorded", "cache_receipts_verified", "extraction_resumable_bitexact",
                      "feature_provenance_complete"),
          requires=("B-001", "B-005"), comparison="same images through this extractor and the Stage 0A reference"),
        S("G2", "W1 object-centric representation", "objects",
          criteria=(_c("acc_gain_object_vs_cls", ">=", "paired top-1 gain of predicted-mask object features over CLS-only features (same head, same data)"),
                    _c("acc_gap_predicted_vs_oracle_masks", "<=", "accuracy lost by using predicted instead of oracle masks (oracle is an ablation only)")),
          invariants=("gt_masks_absent_from_production", "typed_object_state_complete", "oracle_never_in_ledger"),
          comparison="CLS / mask-pooled / ROI / slots on identical frozen features, sequence-disjoint splits"),
        S("G3", "W2 per-observation reliability", "reliability",
          criteria=(_c("ece", "<=", "expected calibration error of the CERTIFIED calibrator on a split disjoint from its fit"),
                    _c("selective_risk_at_target_coverage", "<=", "risk of the selected observations at the preregistered coverage"),
                    _c("shift_detector_auroc", ">=", "AUROC of the shift indicator on held-out shifted vs unshifted observations")),
          invariants=("no_calibrated_claim_without_certificate", "confidence_never_converted_to_likelihood_ratio", "certificate_scope_is_final_test"),
          comparison="certificate criteria frozen before evaluation; raw vs normalised vs calibrated kept separate"),
        S("G4", "W3 evidence integration", "evidence",
          criteria=(_c("paired_nll_vs_best_conventional_baseline", "<=", "set-mode integration minus the best of naive-sum/mean-logit/dedup/prob-average (negative is better)"),),
          invariants=("permutation_invariant", "exact_duplicate_invariant", "no_confidence_inflation_under_duplicates", "numerically_stable",
                      "reproducible", "effective_evidence_accounted", "ledger_verified", "sequential_history_not_mixed_with_set_aggregation"),
          comparison="same records, same classes, same sequences; baselines are conventional pooling rules"),
        S("G5", "W3 belief revision, contradiction and abstention", "belief",
          criteria=(_c("selective_risk_at_target_coverage", "<=", "risk of ACCEPTed decisions at the preregistered coverage"),
                    _c("contradiction_detection_auroc", ">=", "separating sequences with an injected contradictory observation from clean ones")),
          invariants=("history_reconstructs_from_ledger", "contradiction_distinct_from_uncertainty", "abstains_when_unresolved", "decisions_reproducible"),
          comparison="decisions derived by the W3 terminal rule from the ledger-reconstructed belief"),
        S("G6", "W4 predictive latent world model (passive and action)", "world_model",
          criteria=(_c("skill_vs_persistence", ">=", "paired gain of the world model over persistence on held-out sequences (NLL or error; same windows)"),
                    _c("skill_vs_best_baseline", ">=", "paired gain over the best of temporal-average / GRU / ridge"),
                    _c("interval_coverage_abs_error", "<=", "|nominal - empirical| coverage of the predictive intervals on CALIB-scaled residuals")),
          invariants=("no_future_leakage", "provenance_separated", "predicted_never_enters_evidence_ledger", "missing_frames_handled",
                      "action_identifiability_audit_passed"),
          requires=("B-006",), comparison="windows built identically for every model; action stage evaluated on action-labelled data only"),
        S("G7", "W5 active perception", "active_perception",
          criteria=(_c("paired_nll_vs_random", "<=", "final belief NLL of the world-model policy minus random at equal budget"),
                    _c("paired_nll_vs_greedy_ig", "<=", "world-model policy minus the model-free greedy-IG policy at equal budget"),
                    _c("information_per_observation_gain", ">=", "entropy reduction per acquired observation versus the best model-free baseline")),
          invariants=("equal_conditions_hash", "no_label_or_future_access", "cost_accounting_exact", "budget_never_exceeded", "stop_and_abstain_available"),
          comparison="same episodes, candidate sets, costs and budget for every policy; offline replay only"),
        S("G8", "W6 reasoning controller", "controller",
          criteria=(_c("noninferiority_nll_excess", "<=", "model-driven controller NLL minus the deterministic controller (preregistered margin)"),),
          invariants=("proposals_never_evidence", "deterministic_fallback_on_failure", "fails_closed", "no_proprietary_runtime_dependency"),
          requires=("B-010",), comparison="paired non-inferiority against the deterministic controller; margins are mandatory arguments"),
        S("G9", "W7 causal experimental engine", "causal",
          criteria=(_c("calibration_abs_z", "<=", "|z| of observed vs posterior-predicted wrong identifications (truth drawn from the prior)"),
                    _c("out_of_space_detection_rate", ">=", "rate at which a truth outside the hypothesis space is flagged"),
                    _c("identification_rate", ">=", "rate of correct identification within the experiment budget (in-space)")),
          invariants=("observation_cannot_separate_equivalent_hypotheses", "outcomes_only_from_executors", "real_system_needs_approval",
                      "audit_log_replays", "claims_scoped_to_closed_space"),
          requires=("B-011", "B-006"), comparison="SIMULATED testbed only unless a real executor is supplied and approved"),
        S("G10", "Integrated system", "api",
          criteria=(_c("paired_nll_vs_best_conventional_baseline", "<=", "integrated pipeline minus best conventional baseline under the same observation budget"),
                    _c("selective_risk_at_target_coverage", "<=", "risk of ACCEPTed integrated decisions at the preregistered coverage")),
          invariants=("end_to_end_reproducible", "provenance_chain_complete", "stage1b_conformance"),
          requires=(), comparison="all subsystems enabled, equal information and budget, sealed TEST partition"),
        S("G11", "Open-set rejection of unseen parts (V2 extension, stage S10)", "reliability/open-set",
          criteria=(_c("ood_accept_rate_combined", "<=", "share of held-out novel-category rows still ACCEPTED when the combined unfamiliarity rule is added to the V1 rule"),
                    _c("ood_accept_reduction_vs_v1", ">=", "paired drop in novel-category acceptance relative to the V1 rule alone"),
                    _c("id_coverage_loss_vs_v1", "<=", "paired loss of known-class coverage caused by the added rule"),
                    _c("id_accepted_risk_combined", "<=", "accepted-and-wrong share among accepted known-class rows with the added rule")),
          invariants=("threshold_selected_without_evaluation_novelty", "novel_categories_absent_from_class_space", "novel_sequences_absent_from_every_split",
                      "scorers_fitted_on_train_reference_on_calib_only", "deterministic", "unfamiliar_verdict_never_evidence"),
          comparison="same V1 acceptance rule with and without the added rule; sequence-clustered paired differences; novelty = held-out categories of the same dataset"),
        S("G12", "Compositional generalization and relational transfer (draft extension)", "compositional",
          criteria=(_c("comp_hard_accuracy_gain_vs_best_baseline", ">=", "paired accuracy gain of the RHAN object-centric relation head over the best baseline on held-out compositions at a fixed observation budget"),),
          invariants=("scene_splits_disjoint", "held_out_combinations_absent_from_train", "relation_head_uses_learned_representations", "queries_use_predicted_relations_only"),
          requires=(), comparison="identical frozen inputs, equal head size and training budget; scene-clustered paired differences; thresholds frozen after a pilot on baselines"),
    )}
