# 07 — Adaptive Intelligence

## W5 Active perception
Chooses which view to observe next under a cost budget: random, fixed, max-uncertainty, greedy
information gain (default), world-model-shrunk ranker (opt-in). Harness fixes sequences, free first
view, offered views, budget (equal-conditions hash).

## Guarantees
Planners see no labels and no future views. Cost accounting exact. Budget never exceeded. Stop and
abstain always available.

## W6 Reasoning controller
Proposes a next action as typed, strictly parsed JSON. Validator checks proposal against offered.
Guarded controller adds circuit breaker, tamper-evident audit log, mandatory deterministic fallback.
Non-inferiority gate decides if a model-driven controller may replace deterministic one.

## Guarantees
Proposals never become evidence. Every failure falls back. Evidence engine's verdict governs stop
(D-020). No proprietary runtime dependency. Default controller is deterministic.

## Gate
G8 (non-inferiority NLL excess vs deterministic). Blocked by B-010.
