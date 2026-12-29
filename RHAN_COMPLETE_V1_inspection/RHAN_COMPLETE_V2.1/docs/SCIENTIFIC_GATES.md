# Scientific gates G0–G10 (+ G11, a V2 extension gate; G12, a draft research milestone)

A gate is a decision rule written as data *before* the measurement it judges. This build ships the gate machinery, the development-scope measurements and the procedure for
freezing thresholds. **It ships no thresholds and no gate has passed.** Nothing here may be read as a result.

## The rules (enforced in `rhan/evaluation/gates.py`, each with tests)

1. **No default numbers.** Specs shipped in the code have `threshold = None` and `min_clusters = None`. A spec with a missing threshold, minimum number of clusters or derivation is *not
   frozen* and its verdict is **BLOCKED**. There is no default that could be tuned until a gate passes.
2. **Thresholds come from you, with a declared origin.** `GateSpec.freeze(thresholds, min_clusters, derivation)` needs a finite number for every criterion, an integer
   `min_clusters >= 2`, and a derivation that starts with `dev-derived:` (derived on the development partition, see below) or `preregistered:` (fixed in advance, with the id of the
   record). Anything else is a `ConfigError`.
3. **Verdicts use sequence-level uncertainty.** Whole sequences are resampled (a sequence is the cluster; views of one object are not independent). **PASS** needs every invariant to
   hold *and* the conservative bound of every criterion's confidence interval on the right side of its threshold. **FAIL**: an invariant is violated, or a criterion's interval lies wholly on
   the wrong side. **INCONCLUSIVE**: anything in between, or fewer clusters than the power analysis asked for. **BLOCKED**: the spec is not frozen, a metric or invariant was not supplied,
   or (final-test scope) an open blocker makes a real-data verdict impossible.
4. **Only a sealed-test look counts.** The sealed TEST partition is reachable only through `PartitionVault.look`: the exact spec (by hash) must have been frozen and recorded *before*
   the look, there is **one look per gate**, and every freeze and look is an entry in a hash-chained ledger. A `final-test` report is refused unless it carries the look token issued for
   its own frozen spec. Everything evaluated on other data has scope `development` or `smoke` and `counts_as_evidence = False` — in the report, in the summary and in the export.
5. **Open blockers bind.** At final-test scope a gate whose `requires` list names an open blocker is BLOCKED. A blocker you declare resolved (`--resolved B-0xx`) is recorded in the
   report as *your word, not verified by the tool*; an unknown id is an error.
6. **Metrics are measured, not typed.** The collectors read every metric and invariant from stage manifests; a metric that a stage did not produce is "not supplied" and blocks the gate.

## The gates

| Gate | Judges | Criteria (direction) | Invariants checked | Requires (open blockers) |
|---|---|---|---|---|
| G0 | data, splits, rights, leakage | none (structural) | audit passed; splits sequence-disjoint; partition hash recorded; no oracle masks in production; raw images never uploaded; derived-upload rights reviewed (asserted only when a review exists) | B-003, B-004 |
| G1 | W0 frozen encoder and feature cache | parity with Stage 0A features, absolute difference (≤) | encoder revision pinned; weights SHA-256 recorded; cache receipts verified; extraction resumable bit-exactly; feature provenance complete | B-001, B-005 |
| G2 | W1 object-centric representation | accuracy gain of predicted-mask object features over CLS-only (≥); accuracy lost by predicted vs oracle masks (≤) | ground-truth masks absent from production; typed object state complete; oracle never in the ledger | none |
| G3 | W2 per-observation reliability | ECE of the certified calibrator on a disjoint split (≤); selective risk at the preregistered coverage (≤); shift-detector AUROC (≥) | no "calibrated" claim without a certificate; confidence never converted to a likelihood ratio; **certificate scope is final-test** | none |
| G4 | W3 evidence integration | paired NLL against the best conventional baseline (≤, negative is better) | permutation invariance; exact-duplicate invariance; no confidence inflation under duplicates; numerical stability; reproducibility; effective evidence accounted; ledger verified; sequential history not mixed with set aggregation | none |
| G5 | W3 belief revision, contradiction, abstention | selective risk of ACCEPTed decisions (≤); contradiction-detection AUROC (≥) | history reconstructs from the ledger; contradiction distinct from uncertainty; abstains when unresolved; decisions reproducible | none |
| G6 | W4 predictive world model | skill vs persistence (≥); skill vs the best baseline (≥); interval-coverage error (≤) | no future leakage; provenance separated; PREDICTED never enters the ledger; missing frames handled; action-identifiability audit passed | B-006 |
| G7 | W5 active perception | paired NLL vs random (≤) and vs greedy information gain (≤); information per observation (≥) | equal-conditions hash; no label or future access; exact cost accounting; budget never exceeded; stop and abstain available | none |
| G8 | W6 reasoning controller | non-inferiority NLL excess vs the deterministic controller (≤, preregistered margin) | proposals never evidence; deterministic fallback on failure; fails closed; no proprietary runtime dependency | B-010 |
| G9 | W7 causal engine (simulated) | calibration of wrong identifications, \|z\| (≤); out-of-closed-space detection rate (≥); in-space identification rate (≥) | observations cannot separate equivalent hypotheses; outcomes only from executors; a real system needs approval; audit log replays; claims scoped to the closed space | B-011, B-006 |
| G10 | integrated system | paired NLL vs the best conventional baseline at equal views (≤); selective risk at the preregistered coverage (≤) | end-to-end reproducible; provenance chain complete; **Stage 1B conformance** (project spec stage1b-v1) | none (Stage 1B promoted to project spec; true external compatibility unverified) |
| G11 | V2 extension (stage S10): open-set rejection of unseen parts | share of held-out novel-category rows still ACCEPTED with the added rule (≤); paired drop versus the V1 rule (≥); paired known-class coverage loss (≤); accepted-and-wrong share among accepted known rows (≤) | threshold chosen without the evaluation novelty (leave-class-out inside TRAIN/CALIB); novel categories absent from every split; scorers fitted on TRAIN, reference on CALIB; deterministic; an unfamiliar verdict is never evidence | none (thresholds PROPOSED, `configs/prereg/gate_thresholds_v3_ext.json`, not yet approved) |
| G12 | draft: compositional generalization and relational transfer | paired accuracy gain of the RHAN object-centric relation head over the best baseline on held-out compositions at a fixed observation budget (≥) | scene splits disjoint; held-out combinations absent from train; relation head uses learned representations; queries use predicted relations only | none (DRAFT spec, null thresholds, no sealed evaluator; fixture harness only: `rhan/compositional/`, `docs/G12_SPEC.md`) |

Gates G6 and G9 judge components whose open blockers mean they cannot pass in this build regardless of numbers. G10's Stage 1B conformance is now evaluated against the project spec `stage1b-v1`
(promoted from the assumed schema); true external compatibility remains unverified, so a real-data G10 verdict still cannot count as external conformance.

## What is wired and what is not (read this before relying on a gate)

| Capability | State |
|---|---|
| Development-scope reports for every gate (`rhan validate`) | implemented and tested on the smoke fixture; scope `smoke`/`development`, `counts_as_evidence = False` |
| `validate --template`: writes `gates/spec_template.json`, each criterion's DEV measurement next to a **null** threshold (no proposed numbers) | implemented and tested |
| Spec freezing and the vault (freeze, one look per gate, hash-chained ledger, external anchor) | implemented and tested |
| **Sealed-test evaluation through the command line: gate G10 only** (`rhan evaluate --partition test --specs ... --confirm-single-look`) | implemented and tested on a fixture run (the report is labelled with the fixture's scope and cannot count) |
| **Sealed-test evaluation for G1–G9** | **not wired.** The vault and `evaluate_gate(scope="final-test", token=...)` support it, but no command takes a look for those gates: their stages measure on the development partition only. In this build G0–G9 can therefore produce development-scope reports and nothing that counts as evidence. Wiring a per-subsystem evaluator on the released test ids is the main missing piece of the gate programme |
| Real-data measurement of any gate | not done; nothing was trained on real data |

## Freezing a spec and taking the one look (the procedure)

1. Run the pipeline on your real data with `data.scope=development`. (A run with scope `smoke` can exercise the mechanics but its look is labelled `smoke` and cannot count.)
2. `rhan validate --run-dir RUN --template`. Open `RUN/gates/spec_template.json`: each criterion has its DEV measurement and a null threshold.
3. Decide the threshold of each criterion *from what the claim needs*, not from the measurement beside it, and decide `min_clusters` from the power analysis (`required_clusters_for_paired_difference`: the minimum
   effect that matters, the cluster-level spread estimated on DEV, α and power). Write the derivation as `preregistered:<record id>` or `dev-derived:<record id>`. A threshold chosen to sit just
   under the DEV number is exactly the tuning the gates exist to prevent.
4. Save the file, commit it somewhere that is not the run directory, and record the vault's `state()` (record count and head hash) *outside* the run directory — that is what makes a later truncation of the vault ledger detectable.
5. Check `rhan validate --run-dir RUN --specs FILE`: the gate must show a frozen spec (the verdict is still development-scope).
6. Take the look: `rhan evaluate --run-dir RUN --config CFG --partition test --specs FILE --who "<your name>" --confirm-single-look`. The command refuses (without touching TEST) if the spec is not frozen,
   if the confirmation is missing, if the run's scope cannot count, or if a dry run on three DEV sequences crashes (so a harness bug cannot waste the look). One look per gate; it is irrevocable.
7. Report the result whatever it is. A FAIL or INCONCLUSIVE is a result; freezing a different spec afterwards "proves nothing" and the vault refuses it.

## Pre-registering before the run (D-038)

Thresholds chosen after a run has produced its numbers are dev-derived at best. To pre-register, freeze them into the run directory *before S1 starts*:
`python scripts/freeze_thresholds.py --run-dir RUN --spec configs/prereg/gate_thresholds_v2.json --also configs/prereg/g8_margins_v2.json`. The shipped files hold the numbers approved on 2026-12-12 for G2–G10 and the G8 margins (v1 files are kept for the record); the project owner edits them first if wanted. G8 is judged with a positive control, a negative control, a spend criterion and a power check (D-040).
The script keeps a cleaned copy and a sha256 record under `RUN/prereg/`, refuses a different file for the same run, and refuses to freeze once any stage S1–S9 has started
(`--allow-after-start` records `pre_registered: false`). Then `rhan validate --run-dir RUN --specs RUN/prereg/frozen_specs.json` grades every gate against exactly those numbers. Write the printed sha256
down outside the run directory: a hash kept next to its data catches accidents, not a deliberate swap.

## What a gate does not do

A PASS is a statement about one frozen criterion on one sealed partition of one dataset: it does not transfer to other data, other encoders or other budgets. A gate with an open blocker is not a failed
gate, it is a gate that cannot yet be asked. Whether a criterion is the *right* one for a research claim is a scientific judgement the tool cannot make; the freezing procedure only guarantees that the
judgement was made before the number was seen.


## G12 (draft research milestone)
G12 is a DRAFT gate template for compositional generalization and relational transfer (`docs/G12_SPEC.md`). Its thresholds are **null**: a pilot on real data must derive a margin
before the owner freezes it. No sealed-test evaluator is wired. The fixture harness `scripts/g12_harness.py` runs only on a generated fixture, reports scope `smoke` with
`counts_as_evidence = False`, and stays BLOCKED; its unit tests check the split-building rules, the relation head, the baselines and the conservative verdict path.

## G11 (V2 extension)
G11 is a development-scope gate for the open-set rule added in V2 (D-060). Its thresholds are **proposed by the implementer and are not approved**; they bind only when
`scripts/freeze_thresholds.py --addendum configs/prereg/gate_thresholds_v3_ext.json <run>` (an existing run whose S10 has not started) or as part of a new run's freeze. The
addendum is refused when S10 has already run. G11 judges the added rule against the V1 acceptance rule on held-out categories of the same dataset; it says nothing about parts from
another domain. Like G6, G9 and G10, passing G11 would not make the system validated: no sealed-test evaluator is wired for G1-G9 or G11.
