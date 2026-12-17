# G5 Development-Pilot Expansion — Decision Rule and Crash Policy

**Status:** AUTHORIZED 2026-12-05. Owner: Youssef Mekky (signature: Mekky provided). Custodian: Youssef Mekky.
**Decision 2 (expansion-first) approved.** No holdout spent until expanded pilot runs.

## Decision rule (written before looking at results)

Run the expanded development pilot on ≥100 new sequences (≥10 per category), disjoint from
training/calibration/pilot/holdout, with the frozen checkpoint and comparators. Then:

- Expanded-pilot Δ2 **clearly below 0.10** → do not spend the holdout; RHAN does not clear the bar.
- Expanded-pilot Δ2 **comfortably above ~0.15** → proceed with n=316 (power ~0.7–0.9).
- **In between** → Path A: expand the confirmatory population.

One-shot discipline: H-8 is a single authorized opening; an underpowered inconclusive result
burns the holdout.

## Crash policy (case-dependent)

If the run fails after the holdout opens:

- Bug in evaluator code → fix the bug, re-run with the **same** pre-specified analysis plan;
  no analysis change, no new hypotheses, no threshold change.
- Data corruption / missing frames → exclude the affected sequences per the pre-specified
  exclusion list; document; do not impute.
- Comparator or model change after seeing results → requires a **new freeze and new hashes**;
  the run is void and the holdout is burned.
- Any change to margin M (+0.10) or to the bootstrap gate is **forbidden** regardless of outcome.

## Custody

- Custodian: Youssef Mekky performs the holdout opening.
- Trigger phrase (issued only after H-7 published with real OSF URL + timestamp):
  `HOLDOUT-OPEN-AUTHORISED — preregistration: <OSF-URL> — timestamp: <ISO8601>`
- H-8 not issued until H-7 is published.
PY