# Wave 0 — Repository and Architecture Lock

**Status:** PLANNING TARGET · **Version:** 1.0

## Deliverables

- This blueprint and `MANIFEST.sha256`.
- Interface freeze: `contracts/` names, schema ids, version strings.
- Verification harness skeleton (pytest layout, oracle stub).
- ADR-001..ADR-009 accepted.
- Gap register and conflict register.

## Files

`RHAN-ATLAS/**`, `rhan_atlas/contracts/__init__.py`, `pyproject.toml` (new
package under a future implementation root; do not modify the existing app).

## Prerequisites

Read-only audit complete. No code outside `RHAN-ATLAS/` changed.

## Exit gate G0

- Schemas parse and validate a minimal fixture.
- Manifest verifies.
- Every subsystem has an owner and interface in `SUBSYSTEM_REGISTRY.md`.
- No unresolved contradiction in `CONSISTENCY_REPORT.md`.

## Rollback

None needed; this wave is documentation + harness only.
