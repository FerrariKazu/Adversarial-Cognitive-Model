# Wave 5 — First Complete Vertical Slice

**Status:** PLANNING TARGET · **Version:** 1.0

## Flow

`RGB → detection → association → factors → FL-RBPF → belief →
uncertainty/conflict → decision/abstention → audit`.

## Deliverables

- End-to-end CLI: `rhan-atlas run --episode <id>`.
- Real-data episode on the permitted development split.
- Replay tool: `rhan-atlas replay <episode>`.
- Demo notebook/script (not a new app).

## Prerequisites

Waves 1–4; G0–G4 passed.

## Tests

I-01..I-12; replay hash equality; budget exhaustion; missing provenance.

## Acceptance

G6 real: one episode completes; audit reconstructs decision; no unsupported
capability claimed.

## Resources

CPU vertical slice; GPU optional; measured latency.

## Rollback

Keep the synthetic pipeline as the reference; the real encoder is a plug-in.
