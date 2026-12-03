"""Generate deterministic positive/negative schema fixtures.

This is a verification artifact, not RHAN runtime code. Run from anywhere:
    python3 14_VALIDATION/harness/make_fixtures.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "12_SCHEMAS" / "fixtures"


def u(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


H = "a" * 64
I8 = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
Z8 = [0.0] * 8


def entity() -> dict:
    return {
        "entity_id": u(10),
        "belief_version": 0,
        "birth_epoch": 0,
        "existence_probability": 0.9,
        "identity_alternatives": [{"entity_id": u(10), "weight": 1.0}],
        "category_distribution": {"cat": 0.8, "dog": 0.2},
        "attributes": {"color": "black"},
        "spatial_state": {
            "mean": Z8,
            "covariance": I8,
            "sqrt_covariance": I8,
        },
        "visibility": "visible",
        "temporal_history_ref": None,
        "provenance_refs": [u(1)],
        "uncertainty": {"state": 0.1, "model": 0.1, "calibration": 0.0, "dependence": None},
    }


def checkpoint() -> dict:
    return {
        "checkpoint_id": u(20),
        "epoch": 0,
        "created_at_ns": 0,
        "particles": {"path": "particles.npz", "n": 512, "sha256": H, "weights_sha256": H},
        "discrete": {"path": "discrete.npz", "sha256": H},
        "continuous": {"path": "continuous.npz", "sha256": H},
        "categorical": {"path": "categorical.npz", "sha256": H},
        "open_groups": {"path": "open_groups.npz", "sha256": H},
        "ancestry_ids": {"path": "ancestry.npz", "sha256": H},
        "model_versions": {
            "encoder": "enc-1",
            "factor": "fac-1",
            "transition": "tr-1",
            "ontology": "ont-1",
        },
        "schema_version": "1.0",
        "parent_checkpoint_id": None,
        "content_sha256": H,
    }


def status() -> dict:
    return {
        "state": "COMPLETE",
        "reason": None,
        "assignment_tail_bound": 0.01,
        "ess": 300.0,
        "n_particles": 512,
        "resampled": False,
        "mh_performed": False,
        "rejuvenation_acceptance": None,
        "unique_discrete_histories": 400,
        "diversity_status": "OK",
        "budget": {
            "assignments_evaluated": 100,
            "search_nodes_expanded": 10,
            "computations_used": 0,
            "requests_used": 0,
        },
    }


def fixtures() -> dict[str, dict]:
    obs = {
        "observation_id": u(1),
        "ingestion_id": u(2),
        "schema_version": "1.0",
        "payload_sha256": H,
        "content_sha256": H,
        "acquisition_id": u(3),
        "capture_start_ns": 0,
        "capture_end_ns": 0,
        "source": "camera",
        "sensor_id": "sensor-1",
        "session_id": "session-1",
        "modality": "rgb",
        "camera": {"intrinsics": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "extrinsics": None, "frame": "camera"},
        "coordinate_frame": "image_px",
        "quality": {"blur": 0.1, "exposure": 0.0, "resolution": [640, 480], "noise": 0.01},
        "reliability": {"value": 0.9, "source": "estimated", "calibration_version": "cal-1"},
        "provenance_confidence": 0.9,
        "provenance_group": "seq-1",
        "trusted_provenance": True,
        "encoder_version": "enc-1",
        "relationships": [],
        "unknown_fields": [],
        "task_context": "task-1",
    }

    factor = {
        "factor_id": u(4),
        "group_id": "group-1",
        "schema_version": "1.0",
        "proposition": "category",
        "scope": {"entities": [u(10)], "epoch": 0},
        "state_vocabulary": ["cat", "dog"],
        "log_likelihoods": [-0.1, -0.2],
        "calibration_version": "cal-1",
        "quality": {"score": 0.8, "source": "measured"},
        "reliability": 0.9,
        "informativeness": 0.5,
        "source_observation": u(1),
        "acquisition_id": u(3),
        "dependence_class": "independent",
        "neutral": False,
        "certificate": None,
        "producer_version": "p-1",
    }

    group = {
        "group_id": "group-1",
        "factor_ids": [u(4), u(5)],
        "proposition": "category",
        "joint_model": None,
        "dependence": "unknown",
        "calibration_version": None,
        "version": "1",
        "sensitivity": {
            "candidates": [
                {"rho": 0.0, "posterior_summary": {"p": 0.6}, "log_marginal": -1.0},
                {"rho": 1.0, "posterior_summary": {"p": 0.7}, "log_marginal": -1.1},
            ],
            "posterior_range": {"min": 0.6, "max": 0.7},
            "decision_invariance": "SENSITIVE",
            "authoritative_single_posterior": False,
            "independent_is_default": False,
        },
    }

    assoc = {
        "belief_version": 0,
        "epoch": 0,
        "hypotheses": [
            {
                "assignment_id": "a-1",
                "assignment": {
                    "detection_to_entity": {"d-1": u(10)},
                    "births": [],
                    "clutter": [],
                    "missed_entities": [],
                },
                "log_weight": -1.0,
                "rank": 0,
                "tail_bound": 0.01,
            }
        ],
        "inference_status": {
            "state": "COMPLETE",
            "reason": None,
            "assignment_tail_bound": 0.01,
            "ess": 300.0,
            "n_particles": 512,
            "resampled": False,
            "diversity_status": "OK",
            "budget": {
                "assignments_evaluated": 100,
                "search_nodes_expanded": 10,
                "computations_used": 0,
                "requests_used": 0,
            },
        },
        "tail_bound": 0.01,
    }

    belief = {
        "belief_version": 0,
        "epoch": 0,
        "timestamp": {"start_ns": 0, "end_ns": 0},
        "filter": {
            "n_particles": 512,
            "path": "particles.npz",
            "sha256": H,
            "weights_sha256": H,
            "ess": 300.0,
            "resampled": False,
            "rejuvenation_acceptance": None,
        },
        "smoothed": {
            "lag_start_epoch": 0,
            "lag_end_epoch": 0,
            "path": "smoothed.npz",
            "sha256": H,
            "unique_ancestors_min": 400,
            "diversity_status": "OK",
        },
        "boundary": checkpoint(),
        "lag": {"start_epoch": 0, "end_epoch": 0, "checkpoint_epoch": 0, "dropped_through_epoch": None},
        "entities": [entity()],
        "scene_relations": [],
        "events": [],
        "conflicts": [],
        "uncertainty": {"state": 0.1, "model": 0.1, "calibration": 0.0, "dependence": 0.05},
        "inference_status": status(),
        "provenance": {
            "observation_ids": [u(1)],
            "factor_ids": [u(4)],
            "acquisition_ids": [u(3)],
            "checkpoint_id": u(20),
            "provenance_group": "seq-1",
            "trusted_provenance": True,
            "unknown_fields": [],
        },
    }

    conflict = {
        "conflict_id": u(6),
        "proposition": "category",
        "scope": {"entities": [u(10)], "epoch": 0},
        "factor_ids": [u(4), u(5)],
        "conflict_type": "likelihood_opposition",
        "severity": 0.8,
        "retained": True,
        "posterior_modes": [{"state": "cat", "mass": 0.6}, {"state": "dog", "mass": 0.4}],
        "resolution": "unresolved",
        "resolution_refs": [],
        "version": "1",
    }

    pred = {
        "prediction_id": u(7),
        "belief_version": 0,
        "horizon": 1,
        "horizon_seconds": 0.033,
        "prediction_type": "state",
        "predicted": [{"entity_id": u(10), "mean": Z8, "covariance": I8}],
        "uncertainty": {"source": "model", "value": 0.1},
        "model_version": "m-1",
        "extrapolation": False,
    }

    decision = {
        "decision_id": u(8),
        "task": "classify",
        "choice": "cat",
        "posterior": {"cat": 0.8, "dog": 0.2},
        "expected_loss": 0.1,
        "calibration_version": "cal-1",
        "belief_version": 0,
        "conflict_ids": [],
        "evidence_sufficiency": "SUFFICIENT",
        "inference_status": "COMPLETE",
        "dependence_sensitivity": None,
        "budget": {"computations_used": 0, "requests_used": 0, "exhausted": False},
        "abstained": False,
        "abstention_reason": None,
        "escalation": None,
        "limitations": [],
    }

    audit = {
        "audit_id": u(9),
        "sequence": 0,
        "timestamp_ns": 0,
        "episode_id": "ep-1",
        "entry_type": "observation",
        "belief_version": 0,
        "payload": {},
        "prev_hash": None,
        "hash": H,
    }

    return {
        "observation_record": obs,
        "evidence_factor": factor,
        "evidence_group": group,
        "entity_state": entity(),
        "association_belief": assoc,
        "belief_snapshot": belief,
        "lag_boundary_checkpoint": checkpoint(),
        "conflict_record": conflict,
        "state_prediction": pred,
        "decision": decision,
        "audit_entry": audit,
    }


def main() -> None:
    pos = FIX / "positive"
    neg = FIX / "negative"
    pos.mkdir(parents=True, exist_ok=True)
    neg.mkdir(parents=True, exist_ok=True)
    data = fixtures()

    for name, obj in data.items():
        (pos / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")

    # One targeted negative per schema: a required field is removed or a
    # forbidden value is inserted, so each file fails for a stated reason.
    negs = {
        "observation_record": ("add_extra", {"fabricated_provenance": "seq-1"}),
        "evidence_factor": ("neutral_without_certificate", None),
        "evidence_group": ("unknown_without_sensitivity", None),
        "entity_state": ("mean_wrong_length", None),
        "association_belief": ("missing_assignment", None),
        "belief_snapshot": ("missing_filter", None),
        "lag_boundary_checkpoint": ("missing_ancestry", None),
        "conflict_record": ("retained_false", None),
        "state_prediction": ("predicted_mean_wrong_length", None),
        "decision": ("posterior_out_of_range", None),
        "audit_entry": ("bad_hash", None),
    }

    for name, obj in data.items():
        bad = copy.deepcopy(obj)
        kind, payload = negs[name]
        if kind == "add_extra":
            bad.update(payload)
        elif kind == "neutral_without_certificate":
            bad["neutral"] = True
            bad["certificate"] = None
        elif kind == "unknown_without_sensitivity":
            bad["dependence"] = "unknown"
            bad["joint_model"] = None
            bad["sensitivity"] = None
        elif kind == "mean_wrong_length":
            bad["spatial_state"]["mean"] = [0.0] * 7
        elif kind == "predicted_mean_wrong_length":
            bad["predicted"][0]["mean"] = [0.0] * 7
        elif kind == "missing_assignment":
            del bad["hypotheses"][0]["assignment"]
        elif kind == "missing_filter":
            del bad["filter"]
        elif kind == "missing_ancestry":
            del bad["ancestry_ids"]
        elif kind == "retained_false":
            bad["retained"] = False
        elif kind == "posterior_out_of_range":
            bad["posterior"]["cat"] = 2.0
        elif kind == "bad_hash":
            bad["hash"] = "not-a-sha256"
        (neg / f"{name}.json").write_text(json.dumps(bad, indent=2) + "\n")


if __name__ == "__main__":
    main()
