# Dependency Policy

**Status:** NORMATIVE · **Version:** 1.0

## Allowed

- Python 3.10 stdlib.
- NumPy, SciPy (linear algebra, Hungarian implementation may be vendored).
- PyTorch/torchvision for encoders (already in the repo).
- Pillow for image I/O.
- `jsonschema` for validation; PyYAML for config.
- SQLite (stdlib) for the audit index.

## Discouraged / not allowed without an ADR

- A probabilistic programming framework as the core (would replace FL-RBPF).
- A graph neural network / DeepSets / GRU as the evidence core.
- A new database for the first vertical slice.
- Network calls in the inference path.
- Mutable global state.

## Pinning

Exact versions in `requirements-atlas.txt`; hash-locked for reproducible runs. The
existing repository requirements are not modified.

## Vendoring

If Murty/Hungarian is vendored, it must carry its license and a test against
SciPy's `linear_sum_assignment` on small matrices.
