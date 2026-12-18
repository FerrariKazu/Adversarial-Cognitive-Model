# 12 — Schemas

## Run directory layout
<run>/RUN.json (identity), run_config.json, stages/<Sx_name>/ (manifest.json, ckpt_*, log.jsonl),
gates/, evaluation/<tag>/, vault/ledger.jsonl, export/<bundle>/, preflight/, audit/preaudit.json,
sessions.jsonl, sessions.md.

## Stage manifest
status, scope, metrics, invariants, claims, outputs {file: sha256}, digest.

## Stage 1B schema (stage1b-v1)
REQUIRED_VIEW_FIELDS: view_id, sequence_id, frame_id, image_sha256, logits, model_id.
REQUIRED_DECISION_FIELDS: schema, label, top_label, belief, belief_kind, n_eff, n_evidence,
decision, abstain, request_more_evidence, reasons, ledger_head.

## Gate spec
GateSpec with threshold=None, min_clusters=None until frozen. freeze() requires finite thresholds,
min_clusters>=2, derivation starting with dev-derived: or preregistered:.
