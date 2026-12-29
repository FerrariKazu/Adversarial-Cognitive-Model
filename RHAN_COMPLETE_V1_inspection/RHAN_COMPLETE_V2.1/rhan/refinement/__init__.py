"""Lifelong refinement protocol (WP10). EXPERIMENTAL SCAFFOLD: planning, locking, rollback and safety checks exist; refit and promotion are NOT implemented. New package; parent run directory is never written."""

from .types import (RefinementBatch, ChildRun, PromotionDecision, RightsTag, RefinementPlan,  # noqa: F401
                    ControlRoot, LockInfo)
from .lock import acquire_lock, release_lock, force_unlock, LockBusy  # noqa: F401
from .registry import Registry  # noqa: F401
from .control import (control_root_for, tree_digest, parent_identity,  # noqa: F401
                      write_atomic, read_json, write_json)
from .batch import (make_batch, verify_batch, compute_batch_id, compute_content_hash,  # noqa: F401
                    BATCH_IDENTITY_SCHEME, LEGACY_BATCH_IDENTITY_SCHEME, BATCH_IDENTITY_SCHEMES)
from .child import plan_child, run_child, promote_child, rollback_child  # noqa: F401
from .drift import drift_report  # noqa: F401
from .cli import main, register  # noqa: F401

__all__ = ["RefinementBatch", "ChildRun", "PromotionDecision", "RightsTag", "RefinementPlan",
           "ControlRoot", "LockInfo", "acquire_lock", "release_lock", "force_unlock", "LockBusy",
           "Registry", "control_root_for", "tree_digest", "parent_identity",
           "write_atomic", "read_json", "write_json", "make_batch", "verify_batch",
           "compute_batch_id", "compute_content_hash",
           "BATCH_IDENTITY_SCHEME", "LEGACY_BATCH_IDENTITY_SCHEME", "BATCH_IDENTITY_SCHEMES",
           "plan_child", "run_child", "promote_child", "rollback_child", "drift_report",
           "main", "register"]
