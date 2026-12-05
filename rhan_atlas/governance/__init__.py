"""Governance tooling: authorization records and blocker derivation.

Nothing in this package grants permission. It records explicit approvals and
computes what remains blocked.
"""

from rhan_atlas.governance.authorization import (
    AUTHORIZATION_CATEGORIES,
    G5_DECISION_REQUIREMENTS,
    AuthorizationRecord,
    AuthorizationRegistry,
    g5_authorization_report,
    load_registry,
    save_registry,
)

__all__ = [
    "AUTHORIZATION_CATEGORIES",
    "G5_DECISION_REQUIREMENTS",
    "AuthorizationRecord",
    "AuthorizationRegistry",
    "g5_authorization_report",
    "load_registry",
    "save_registry",
]
