# 19 — Runtime Inference Lifecycle

## 1. Operation catalogue (mandatory vs. adaptive)

| # | Operation | Mandatory? | Component | Notes |
|---|-----------|-----------|-----------|-------|
| 1 | Input validation | **Mandatory** | OBM | Reject/quarantine invalid |
| 2 | Hash and canonicalisation, duplicate check | **Mandatory** | OBM | Duplicate ⇒ skip 3–11, record multiplicity |
| 3 | Encoding | Adaptive (skipped for duplicates/cached/keyframe-gated) | ENC | Tier T1+ |
| 4 | Observation record, provenance and trace write | **Mandatory** | OBM/MAS | Before any inference |
| 5 | Entity association | Adaptive depth | EAE | Required if entities exist |
| 6 | Evidence relationship estimation | Deterministic part mandatory; learned part adaptive | ERP | |
| 7 | Reliability assessment | Mandatory (cheap heads) | ELA | |
| 8 | Evidence integration | **Mandatory** | ELA | |
| 9 | Conflict handling | Mandatory test; deep analysis adaptive | BSM | |
| 10 | Belief revision | **Mandatory** | BSM | |
| 11 | World-state update | Mandatory if PWM active | PWM | |
| 12 | Future-state prediction | Adaptive | PWM | Only when decision/VOI needs it |
| 13 | Uncertainty assessment | **Mandatory** | BSM | MC draws by tier |
| 14 | Decision evaluation | **Mandatory** | DAG | |
| 15 | Active observation selection | Adaptive | VCC | If channels exist and decision unmet |
| 16 | Computation allocation | **Mandatory** (cheap) | VCC | |
| 17 | Memory update | **Mandatory** (episodic); consolidation deferred | MAS | |
| 18 | Output generation | **Mandatory** | DAG | |

## 2. Lifecycle (single observation)

```mermaid
flowchart TB
  IN["Raw input"] --> V1{"1 Valid?"}
  V1 -- "no" --> REJ["Record rejection, return INVALID"]
  V1 -- "yes" --> H["2 Hash, canonicalise"]
  H --> D{"Exact duplicate?"}
  D -- "yes" --> DUP["Record multiplicity, link to canonical OR, no evidence change"] --> DEC
  D -- "no" --> OR["4 Create OR, write trace"]
  OR --> CP["16 Compute plan (initial tier)"]
  CP --> EN["3 Encode"]
  EN --> AS["5 Associate entities"]
  AS --> RL["6 Relations: deterministic then learned"]
  RL --> RE["7 Reliability"]
  RE --> EV["8 Evidence integration"]
  EV --> CF["9 Conflict test"]
  CF --> BR["10 Belief revision"]
  BR --> WU["11 World update"]
  WU --> UA["13 Uncertainty assessment"]
  UA --> DEC["14 Decision evaluation"]
  DEC --> EX{"Stopping criteria met?"}
  EX -- "no, compute helps" --> ESC["Escalate tier (components)"] --> AS
  EX -- "no, observation helps" --> AO["15 Active observation selection"] --> OUT["REQUEST output"]
  EX -- "yes" --> PRD{"Prediction needed?"}
  PRD -- "yes" --> PR["12 Predict future states"] --> OUT2["18 Output"]
  PRD -- "no" --> OUT2
  OUT --> MEM["17 Memory update"]
  OUT2 --> MEM
```

## 3. Epoch semantics (batches and multi-view)

Observations arriving within a synchronisation window form an **epoch**; steps 3–10 run on the epoch's canonical set (so within-epoch order is immaterial); steps 11+ run once per epoch. In *static multi-view mode* (a bag of views with no temporal structure) the entire bag is one epoch with entities flagged `EXCHANGEABLE`.

## 4. Streaming and asynchronous operation

```mermaid
sequenceDiagram
  participant SRC as Sources
  participant ING as Ingest queue
  participant GPU as Encoder worker (GPU)
  participant CPU as Ledger and belief worker (CPU)
  participant PW as World-model worker
  participant POL as Policy worker
  participant OUT as Output bus
  SRC->>ING: observations (timestamped)
  ING->>CPU: validated + hashed ORs (mandatory path)
  ING->>GPU: ORs needing encoding (priority by importance)
  GPU->>CPU: ETI results (async)
  CPU->>CPU: epoch closes on window or deadline
  CPU->>PW: updated beliefs, associations
  PW->>CPU: predictions and surprise (async)
  CPU->>POL: belief summary
  POL->>OUT: acquisition requests
  CPU->>OUT: decisions with trace id
  Note over CPU,OUT: Anytime: earlier decision may be superseded by later one with explicit revision link
```

* **Deadlines:** each epoch closes at window end or deadline; encoder results arriving late are folded into the *next* epoch with `LATE_ARRIVAL` flag, or revise the previous epoch's belief if the stream semantics allow (static) — revisions are explicit events.
* **Idempotency:** replaying an ingest log yields identical ledgers and beliefs (deterministic seeds recorded in trace; sampling uses counter-based RNG seeded by (epoch id, component id)).
* **Backpressure:** drop adaptive work (tier escalations, predictions) before mandatory work; *never* drop observations silently — overflow raises `OVERFLOW` event with the affected ids.
* **Out-of-order arrivals:** ORs carry capture timestamps; for EXCHANGEABLE entities order is irrelevant; for ORDERED entities, the belief is recomputed from the epoch where the late item belongs (bounded rollback window $W_{\mathrm{rb}}$; beyond it the item is accepted as evidence with inflated timing uncertainty and flagged).

## 5. Latency budget breakdown (T1, reference)

| Step | Budget |
|------|--------|
| Validation + hash | 3 ms |
| Encoding (ViT-S 224) | 20–35 ms GPU |
| Association | 8 ms |
| Relations (S=16) | 5 ms CPU |
| Evidence + aggregation | 5 ms |
| Revision, conflict, uncertainty (N_MC=32) | 10 ms |
| Decision | 1 ms |
| Trace write | 2 ms (async flush) |

## 6. Failure and edge-case handling

| Case | Behaviour |
|------|-----------|
| Encoder failure | OR retained, `ENCODING_FAILED`, no evidence; retry by policy |
| No entity detected | Evidence about *scene*/background; `NO_ENTITY` question |
| Observation contradicts everything (surprise extreme) | Quarantine candidate; conflict analysis with $\mathsf E_{\mathrm{src}}$ as prominent; no write to semantic memory |
| Provenance metadata arrives late | Relation updated, ledger recomputed (retraction-style cascade), revision event emitted |
| Budget exhausted | `BUDGET_STOP` certificate, strict thresholds |
| Clock skew | Timestamp uncertainty inflated; order flagged |

## 7. Determinism and reproducibility
Seeds, model versions, configuration hash and tier plans are written to the trace per epoch; given the trace and ORs, the epoch can be re-executed exactly (GPU nondeterminism handled by tolerance-bounded comparison with documented bitwise guarantees limited to CPU structural paths: canonicalisation, gate, set aggregation of cached log-evidence).
