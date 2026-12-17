# 23 — Resource and Deployment Architecture

## 1. Three configurations

| | **Minimum Demonstration (MD)** | **Full Research (FR)** | **Long-term Scaling (LS)** |
|--|--|--|--|
| Purpose | Milestones A–C, passive-static, CO3D | Milestones A–G, all modes | Multi-domain, multimodal, embodied deployment |
| Backbone | ViT-S/14 (frozen) + LoRA | ViT-B/14 (frozen) + LoRA, optional partial unfreeze | ViT-L/14 or larger, multiple adapter families |
| Token dim / slot dim | 384 / 256 | 384 / 256 (768 backbone→384) | 512 / 384 |
| Entities per scene | ≤ 8 | ≤ 32 | ≥ 128 with hierarchical scene graph |
| Evidence items per entity | ≤ 32 | ≤ 64 | ≤ 256 (sparse relation graph, blocked sampling) |
| Relation samples $S$ | 16 | 16/64 | 16/64/256 |
| MC draws $N_{\mathrm{MC}}$ | 32 | 32/128 | 32/128/512 |
| PWM | viewpoint dynamics (6a) | full dynamics (6b) | long-horizon hierarchical |
| Modalities | RGB | RGB + depth (+ audio/text) | any registered |

## 2. Training requirements

| Config | GPUs | Memory | Wall-clock (A–C) | Wall-clock (A–G) | Storage |
|--------|------|--------|------------------|------------------|---------|
| MD | 1×24 GB (e.g., 4090/A5000) | 64 GB RAM | ≈ 1–2 weeks | n/a | 1 TB NVMe (CO3D subset, caches, artefacts) |
| FR | 4×80 GB (A100/H100) + 1×24 GB dev | 512 GB RAM | ≈ 3–5 days | ≈ 4–8 weeks | 20–50 TB (data + ledger + trace) |
| LS | 32+ GPUs, multi-node | TB-scale | n/a | continuous | PB-scale object store |

Mixed precision (bf16) for backbone-related compute; **fp32 for ledger, aggregation, belief, conflict test** (numerical stability of log-sum-exp and invariance tests); deterministic seeds in structural paths.

## 3. Inference requirements and latency (per observation, T1)

| Component | Hardware | Latency | Memory |
|-----------|----------|---------|--------|
| ENC ViT-S/14, 224 px | GPU (or CPU-int8: ~250 ms) | 20–35 ms | 0.3 GB |
| EAE slots + association | GPU | 8 ms | 0.2 GB |
| ERP + ELA + BSM (CPU) | 4 cores | 20 ms | < 0.5 GB per session |
| PWM (per epoch, $K\le8$) | GPU/CPU | 6 ms | 0.2 GB |
| VCC policy | CPU | 3 ms | < 0.1 GB |
| MC-VOI (T2) | CPU/GPU | 80–300 ms | 0.5 GB |
| MAS (episodic write, ANN index) | CPU | 2 ms (async) | scales with history |

**Per-session state** (ledger, entity table, belief, relation samples): ≈ 5–30 MB for ≤ 64 items; embeddings dominate (256 tokens × 384 × fp16 ≈ 200 KB/observation; stored compressed/pooled in hot tier, full tokens in warm tier).

## 4. Data storage architecture

```mermaid
flowchart LR
  subgraph HOT["Hot (NVMe, ms)"]
    L["Ledger + relation store + belief snapshots (relational DB)"]
    V["Vector index (ANN) for appearance/identity"]
    TR["Trace (append-only, hash-chained)"]
  end
  subgraph WARM["Warm (SSD/object, s)"]
    T["ETI token caches"]
    A["Artefacts: relation samples, per-sample posteriors"]
  end
  subgraph COLD["Cold (object store, min)"]
    R["Raw observations (content-addressed blobs)"]
    ARCH["Archived episodes and branches"]
  end
  L --> T --> R
  TR --> A
```

* Raw blobs are content-addressed (hash = id), which makes exact-duplicate storage free.
* The ledger and trace are in a transactional store with write-ahead logging and periodic signed digests.
* Retention: tiering by age and importance; retraction/tombstoning supported.

## 5. Model scaling rules

* **Scale the backbone and adapters first**; keep ELA/BSM compact (they are small by design: ≈ 5–20 M parameters).
* **Scale the relation and evidence heads only after** the gate shows capacity-limited behaviour (train-vs-val gap small, underfitting evidence).
* **PWM:** scale entity latent dims and ensemble size before adding depth; keep message passing sparse.
* **Policy networks:** stay small (≤ 1 M) — their targets are distilled from computation, so capacity is rarely limiting.

Approximate parameter budget (FR): backbone 86 M (frozen), adapters 3 M, EAE 25 M, ERP heads 8 M, ELA heads 15 M, BSM gates 1 M, PWM 40 M (×3 ensemble heads share trunk), policies 2 M ≈ 80 M trainable.

## 6. Efficient inference techniques

* Token caching for duplicates and for crops re-used in T2; ETI cached by `(content_hash, encoder_version, adapter_set)` — exact duplicates never re-encode.
* int8/fp8 backbone inference with calibration check (no degradation beyond tolerance on VAL; ELA stays fp32).
* Early exit at T1 when stop criteria hold.
* Batch encoding across cameras/streams; priority queue by decision importance.
* Sparse relation graph beyond 64 items (k-NN on forensic features, blocked Gibbs).
* Distilled single-pass relation head for T1; sampling only at T2.
* ONNX/TensorRT compilation for ENC and EAE; CPU C++/Rust for ledger/ELA (deterministic path).

## 7. Modular deployment

```mermaid
flowchart TB
  subgraph EDGE["Edge device / platform"]
    S["Sensors"]
    OBMe["OBM (validate, hash, trace)"]
    ENCe["ENC (optional local)"]
  end
  subgraph SVC["Services (local or cloud)"]
    ENCs["ENC service (GPU)"]
    EAEs["EAE + ERP service"]
    ELAs["ELA + BSM service (CPU, deterministic)"]
    PWMs["PWM service"]
    VCCs["VCC service"]
    DAGs["DAG service"]
    MASs[("MAS: ledger, memory, trace")]
  end
  S --> OBMe --> ENCe
  OBMe --> ENCs
  ENCs --> EAEs --> ELAs --> DAGs
  ELAs <--> PWMs
  ELAs --> VCCs
  VCCs --> OBMe
  OBMe --> MASs
  ELAs --> MASs
  DAGs --> MASs
```

* **Services communicate via the schemas of file 20** (versioned messages); every service can be replaced by a baseline implementation (e.g., DeepSets ELA) because the contract is the same.
* **Incremental deployment:** components turn on in milestone order; the capability manifest announces what is active.

## 8. Local vs. cloud

| Concern | Local (edge) | Cloud |
|---------|--------------|-------|
| Latency-critical encode/decision | ✔ (small encoder, T0/T1) | ✔ with network latency |
| Privacy-sensitive raw data | ✔ (never leaves device; hashes and tokens only if policy permits) | Only with consent |
| Heavy relation/MC-VOI/PWM T2–T3 | Limited | ✔ |
| Continual-learning offline training | ✘ | ✔ |
| Audit store | Local with signed digest export | Central |

Connectivity loss ⇒ local T0/T1 with stricter thresholds (`BUDGET_LIMITED`), queued synchronisation of trace.

## 9. Security and integrity (minimum)
Signed ingestion for VERIFIED provenance; trace hash-chain with external digest; role-based access to retraction and trust-verification (these change beliefs); poisoning monitors (source error statistics); model artefacts signed with schema/gate metadata.

## 10. Practical development targets

| Target | Definition | Time |
|--------|-----------|------|
| **T-Demo** | MD config end-to-end: CO3D-based constructed evidence episodes → decision with trace, conflict, abstention; baseline comparisons | after Milestone C |
| **T-Research** | FR config with PWM, active retrieval, depth | after Milestone F |
| **T-Platform** | Unified deployment with continual learning, audit | after Milestone G |

The system never requires all components running at once: T0/T1 on a laptop-class machine (with an int8 backbone) is a supported, validated operating point.
