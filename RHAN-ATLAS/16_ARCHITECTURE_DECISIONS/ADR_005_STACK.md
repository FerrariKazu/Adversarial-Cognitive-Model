# ADR-005 — Python 3.10 + NumPy/SciPy Core, PyTorch Encoders

**Status:** Accepted

## Context

The repository already uses Python 3.10, PyTorch, NumPy/SciPy, Pillow. The filter
must be testable independently of the encoder.

## Decision

Implement contracts/observation/inference/belief in Python with NumPy/SciPy;
keep PyTorch confined to `perception/`; use JSON + npz + SQLite for storage;
`jsonschema` for validation.

## Consequences

- The mathematical core runs on CPU with no GPU dependency.
- The encoder is a plug-in with a typed interface.
- No new framework or database is required for the first slice.

## Rejected alternatives

A probabilistic programming language (would replace the committed filter);
a compiled language (unnecessary for the first profile); a new graph database.
