"""H-2 near-duplicate audit primitives (planning/specification support only).

Re-exports the append-only audit log (Wave 1) for convenience.
"""

from rhan_atlas.audit.log import AuditLog, AuditVerification, audit_hash

__all__ = ["AuditLog", "AuditVerification", "audit_hash"]
