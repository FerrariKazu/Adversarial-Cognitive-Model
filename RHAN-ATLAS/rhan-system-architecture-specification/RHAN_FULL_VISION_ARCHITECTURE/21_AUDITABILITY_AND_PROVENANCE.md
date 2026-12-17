# 21 — Auditability and Provenance

## 1. Principle

RHAN's explanations are **views over recorded computations**. A statement may appear in an explanation only if it can be bound to a trace record (a *citation*) whose content logically entails it. Natural-language rendering is a **presentation layer** with no access to model internals other than the trace.

## 2. The Computation Trace

An **append-only, hash-chained** log. Each record:

```yaml
TraceRecord:
  record_id: uuid
  prev_hash: sha256        # hash chain for tamper-evidence
  hash: sha256
  epoch_id: int
  component: enum
  operation: string        # e.g. CANONICALISE, ASSOCIATE, SAMPLE_RELATIONS, EVIDENCE_HEAD, AGGREGATE, CONFLICT_TEST, REVISE, PREDICT, VOI, DECIDE
  inputs: list<Ref<any>>
  outputs: list<Ref<any>>
  parameters: {model_version, config_hash, tier, rng_seed, n_samples}
  assumptions_used: list<assumption_id>
  mode: enum[DETERMINISTIC, LEARNED, PROBABILISTIC, METADATA]
  timing: {start, end, cost}
```

Large tensors are stored as content-addressed artefacts; the trace stores hashes and summary statistics so any record can be re-executed.

## 3. Reconstruction capabilities (requirement → mechanism)

| Question | Mechanism |
|----------|-----------|
| Which observations were received? | OBM log: all ORs including REJECTED/QUARANTINED/RETRACTED |
| Which were duplicates? | `DuplicateNotice` records (hash equality) with canonical link |
| Which relationships were inferred? | `Relation` records with `mode ∈ {LEARNED, PROBABILISTIC}` and estimator versions |
| Which came from explicit metadata? | `Relation.mode = METADATA` and the `basis.fields_used` pointing to OR fields with their `verification` |
| Which evidence supported a belief? | `Proposition.support_set/oppose_set` and `EvidenceAccounting` (recomputed leave-outs) |
| What caused a belief revision? | `RevisionRecord.cause` — items, clusters, surprise, retraction |
| What remained uncertain? | `UncertaintyReport` and open `Question`s |
| Which predictions were made? | `PredictionLog` entries and their resolutions |
| Why was more data/compute requested? | `AcquisitionPlan.voi` components, `target_question`, or `ComputePlan.reason_codes` and `StoppingCertificate` |
| Which assumptions mattered? | `assumptions_used` per record; *assumption sensitivity* via recomputation without the assumption |

## 4. Explanation generation (strictly derived)

```mermaid
flowchart LR
  T["Trace + ledger"] --> Q["Explanation query planner (deterministic)"]
  Q --> F["Fact extraction: structured facts each with citation ids"]
  F --> V["Entailment verifier: each fact re-derivable from cited records"]
  V --> R["Renderer (template or constrained LM)"]
  R --> S["Citation-checker: every sentence maps to verified facts"]
  S --> O["Explanation + citation index"]
  V -- "fails" --> X["Drop fact, log unsupported"]
  S -- "uncited sentence" --> X
```

* **Allowed content:** facts of the form "item $i$ contributed $+x$ nats to $y$ (leave-out recomputation #r)", "items $i,j$ were assigned cluster $c$ with probability $p$ by estimator $v$", "relation $r$ came from metadata field $f$ (VERIFIED)", "decision blocked by sufficiency component $S_k$".
* **Forbidden content:** attention-weight explanations, saliency as justification, similarity as causation, any claim not bound to a citation.
* **Renderer constraint:** if a language model is used for fluency it is restricted to rephrase the verified fact list (no new entities/numbers); a post-check compares numbers and entities against the fact list.
* **Counterfactual explanations** are produced by *executing* the counterfactual (file 14) and citing the run.

## 5. Distinguishing computation from post-hoc narrative

Every output carries `explanation_kind ∈ {TRACE_DERIVED, HYPOTHETICAL_RUN, NOT_EXPLAINABLE}`. Anything not derivable is reported as `NOT_EXPLAINABLE` with the reason (e.g., "encoder token features are not interpretable"). Saliency/attention visualisations, if offered, are labelled `DIAGNOSTIC_VISUALISATION` and cannot be cited in explanations.

## 6. Evidence-accounting audit

For any decision:

1. Retrieve the exact epoch and ledger snapshot.
2. Recompute $\bar p$ from stored log-evidence and relation samples (deterministic CPU path).
3. Compare to the stored value: must match to bitwise (CPU path) / tolerance (GPU-derived evidence heads, which are cached as outputs).
4. Re-run leave-one-out and compare to stored accounting.
5. Report discrepancies as `AUDIT_FAIL` and block promotion of that release.

## 7. Audit tools (interfaces)

| Tool | Function |
|------|----------|
| `audit.replay(epoch)` | Re-executes the epoch from stored artefacts, compares outputs |
| `audit.why(decision_id)` | Returns verified fact list + citation index |
| `audit.whatif(epoch, intervention)` | Runs family-E counterfactual |
| `audit.lineage(memory_entry)` | Returns dependency graph to ORs |
| `audit.retract(or_id)` | Dry-run cascade impact |
| `audit.integrity()` | Verifies hash chain, reference integrity, tri-state integrity |
| `audit.capability()` | Dumps the CapabilityManifest at that time |

## 8. Privacy and retention

Trace records reference raw data by hash; tombstoning raw blobs leaves the trace intact (hash, metadata) while making content unrecoverable; explanation generators must handle tombstoned references (`CONTENT_REDACTED`).

## 9. Audit metrics (to be monitored in operation)

* Citation coverage (fraction of explanation sentences with verified citations) = 100% required.
* Replay fidelity (fraction of epochs reproduced within tolerance) ≥ 99.9% (GPU) and 100% (CPU structural paths).
* Retraction cascade completeness (post-cascade invariants satisfied) = 100%.

## 10. Limitations
* The trace explains *what the system computed*, not *why a neural head produced a given number*; internal neural features remain opaque and are reported so.
* Hash chaining gives tamper-evidence, not tamper-proofing; an external anchor (periodic signed digest) is recommended for deployments where it matters.
