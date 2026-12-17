# Budget Exhaustion Reference Example

**Status:** ILLUSTRATION · **Version:** 1.0

## Setup

Task requires a decision. Belief has high conflict. Budget: 3 computation
refinements per epoch, 2 sensing requests per episode. Start: 0 used.

## Trace

1. Refinement 1 (high-res crop of `O2`) → replaces factor, `VOC=0.04` → accepted.
2. Refinement 2 (more particles for the epoch) → `VOC=0.02` → accepted.
3. Refinement 3 (re-run association with a larger cap) → `VOC=0.01` → accepted.
4. Refinement 4 requested → blocked, `budget.exhausted=true`.
5. Sensing request 1 → new observation, new acquisition id, belief revised.
6. Sensing request 2 → second new observation, revised.
7. Request 3 blocked.

## Output

`Decision {abstained: maybe, budget:{computations_used:3, requests_used:2,
exhausted:true}, inference_status, conflict_ids, limitations:["BUDGET_EXHAUSTED"]}`.

If the decision remains unstable, the system abstains or escalates; it does not
invent a third request.

## Test

I-08 asserts the third computation is applied, the fourth is blocked, and the
decision reports exhaustion. A refinement must have
`creates_new_observation=false` and a `supersedes` link.
