# 04 — Observation and Evidence

## W2 Reliability
Per-observation evidence and reliability: semantic head logits -> score; temperature/vector calibrators
on CALIB; deep ensembles; evidential (Dirichlet) head; learned error predictor; class-conditional
Mahalanobis shift indicator; selective-risk thresholds; heuristic quality/visibility estimators.
Certificate with a scope is the only route to ReliabilityStatus.VALIDATED.

## Evidence boundary
Evidence is a score, never silently a likelihood ratio. Nothing "calibrated" without a passed
certificate. Every number reported on data disjoint from its fit.

## Stage 1B conformance
Promoted assumed-v0 -> stage1b-v1. Validators: validate_view_output, validate_decision_output.
Conformance: run_conformance() against bundled fixtures.
