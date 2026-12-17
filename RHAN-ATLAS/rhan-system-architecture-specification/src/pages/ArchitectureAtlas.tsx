import { ArchitectureDiagram, DataFlowDiagram, SequenceDiagram, type DataFlowNode, type DataFlowEdge, type SequenceParticipant, type SequenceMessage } from "../components/visual";
import { IllustrationFigure } from "../components/IllustrationFigure";
import { ObservationToBelief } from "../components/illustration/ObservationToBelief";
import { AuthoritativeEquation, SourceLink } from "../components/AuthoritativeEquation";
import { LagWindowDiagram } from "../components/LagWindowDiagram";
import { ActivePerceptionLoop } from "../components/illustration/ActivePerceptionLoop";
import { UnifiedMemoryArchitecture } from "../components/illustration/UnifiedMemoryArchitecture";
import { EpisodicWorldStateMemory } from "../components/illustration/EpisodicWorldStateMemory";
import { GateDependency } from "../components/illustration/GateDependency";
import { MemoryHierarchy } from "../components/illustration/MemoryHierarchy";
import { TrainingDataFlow } from "../components/illustration/TrainingDataFlow";
import { ContinualLearningModelEvolution } from "../components/illustration/ContinualLearningModelEvolution";
import { SupervisionAndDataArchitecture } from "../components/illustration/SupervisionAndDataArchitecture";
import { MultiObjectiveTrainingArchitecture } from "../components/illustration/MultiObjectiveTrainingArchitecture";
import { AdaptiveComputationDecisionControl } from "../components/illustration/AdaptiveComputationDecisionControl";
import { BeliefRevision } from "../components/illustration/BeliefRevision";
import { StructuralCausalReasoning } from "../components/illustration/StructuralCausalReasoning";
import { getStatusSnapshot } from "../lib/status";

/**
 * Architecture Atlas — one section per prioritized concept area from
 * audit/prioritized_visual_coverage_v2.md. Every diagram states its purpose,
 * its authoritative sources, and whether the depicted capability is
 * implemented (Wave 0–3) or specified-only. Diagrams are technical
 * illustrations; the linked documents are normative.
 */

type Status = "implemented" | "partial" | "specified" | "deferred";

const statusChip: Record<Status, { cls: string; label: string }> = {
  implemented: { cls: "border-emerald-500/50 bg-emerald-500/10 text-emerald-300", label: "implemented (Wave 0–3)" },
  partial: { cls: "border-amber-500/50 bg-amber-500/10 text-amber-300", label: "partially implemented" },
  specified: { cls: "border-sky-500/50 bg-sky-500/10 text-sky-300", label: "specified — not implemented" },
  deferred: { cls: "border-slate-600/60 bg-slate-700/20 text-slate-400", label: "specified — deferred" },
};

function SectionHeader({ n, title, status, purpose }: { n: string; title: string; status: Status; purpose: string }) {
  return (
    <div className="mb-5 mt-14 border-b border-slate-800 pb-3">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-2xl font-semibold tracking-tight text-white">
          {n}. {title}
        </h2>
        <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${statusChip[status].cls}`}>{statusChip[status].label}</span>
      </div>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">
        <span className="font-semibold text-slate-300">Purpose. </span>
        {purpose}
      </p>
    </div>
  );
}

function ImplNote({ children }: { children: React.ReactNode }) {
  return (
    <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/30 p-5 text-sm leading-7 text-slate-300">
      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">Implemented vs specified</p>
      {children}
    </div>
  );
}

// --- A1: complete architecture ---------------------------------------------

const atlasLayers = `
flowchart TB
    subgraph L1 [Acquisition and encoding — SS1, SS2]
        direction LR
        CAM[("RGB camera (fixed profile)")]
        SS2["SS2 Observation manager\nvalidate · hash · canonicalize · persist"]
        SS1["SS1 Encoders\ntyped measurements + proposition likelihoods"]
        CAM --> SS2 --> SS1
    end

    subgraph L2 [Evidence construction — SS3, SS4, SS5, SS6]
        direction LR
        SS3["SS3 Entity association\nproposals only (Murty / B&B)"]
        SS4["SS4 Evidence-factor compiler\nφ_g per proposition"]
        SS5["SS5 Dependence engine\nR_g, joint groups, unknown flags"]
        SS6["SS6 Reliability and uncertainty\ncalibrated, separate from confidence"]
        SS3 --> SS4 --> SS5 --> SS6
    end

    subgraph L3 [Belief — sole posterior writer — SS7]
        direction LR
        SS7["SS7 Belief engine\nFL-RBPF · smoothing · checkpoints\nledger-checked single application"]
    end

    subgraph L4 [Projection and prediction — SS8]
        SS8["SS8 World model\npredicts; never writes observations"]
    end

    subgraph L5 [Adaptation and decision — SS9, SS10, SS11]
        direction LR
        SS9["SS9 Active perception\nVOI of a NEW observation"]
        SS10["SS10 Adaptive computation\nvalue of reprocessing"]
        SS11["SS11 Decision\noutput · abstention · escalation"]
    end

    subgraph L6 [Persistence — SS12, SS13]
        direction LR
        SS12["SS12 Memory\nepisodic · semantic · world · procedural"]
        SS13["SS13 Audit\nappend-only reconstruction"]
    end

    SS1 --> SS3
    SS6 --> SS7
    SS7 --> SS8
    SS7 --> SS11
    SS8 --> SS9
    SS8 --> SS10
    SS9 -->|"sensing action: new acquisition id"| SS2
    SS10 -->|"computation action: no new witness"| SS4
    SS11 --> SS12
    SS7 -.->|"belief snapshot (versioned)"| SS12
    SS13 -.->|"reconstructs"| SS12

    classDef acq fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    classDef ev fill:#a855f715,stroke:#a855f7,color:#f1f5f9;
    classDef bel fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef wm fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    classDef ad fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef per fill:#64748b15,stroke:#64748b,color:#f1f5f9;
    class CAM,SS1,SS2 acq;
    class SS3,SS4,SS5,SS6 ev;
    class SS7 bel;
    class SS8 wm;
    class SS9,SS10,SS11 ad;
    class SS12,SS13 per;
  `;

// --- A2: information flow ---------------------------------------------------

const flowNodes: DataFlowNode[] = [
  { id: "raw", label: "raw bytes", type: "source" as const, subsystem: "sensors", ports: { inputs: [], outputs: ["bytes"] } },
  { id: "validate", label: "SS2 validate", type: "transform" as const, subsystem: "evidence", ports: { inputs: ["bytes"], outputs: ["schema-valid record"] } },
  { id: "hash", label: "SS2 payload_sha256 + content_sha256", type: "transform" as const, subsystem: "evidence", ports: { inputs: ["record"], outputs: ["hashed record"] } },
  { id: "retrans", label: "SS2 exact-retransmission test (acquisition_id)", type: "decision" as const, subsystem: "evidence", ports: { inputs: ["hashed record"], outputs: ["one witness | two records (dep. unknown)"] } },
  { id: "encode", label: "SS1 encoder: detections, masks, tokens, typed heads", type: "transform" as const, subsystem: "perception", ports: { inputs: ["witness"], outputs: ["typed measurements"] } },
  { id: "assoc", label: "SS3 association proposals", type: "transform" as const, subsystem: "inference", ports: { inputs: ["measurements"], outputs: ["assignment matrix + births/clutter"] } },
  { id: "factors", label: "SS4 factor compilation φ_g", type: "transform" as const, subsystem: "evidence", ports: { inputs: ["proposals", "measurements"], outputs: ["proposition factors"] } },
  { id: "dep", label: "SS5 dependence grouping R_g", type: "transform" as const, subsystem: "evidence", ports: { inputs: ["factors"], outputs: ["joint groups + unknown flags"] } },
  { id: "rel", label: "SS6 reliability/uncertainty attachment", type: "transform" as const, subsystem: "evidence", ports: { inputs: ["groups"], outputs: ["annotated factors"] } },
  { id: "flrbpf", label: "SS7 FL-RBPF batch update", type: "transform" as const, subsystem: "inference", ports: { inputs: ["annotated factors"], outputs: ["posterior + status"] } },
  { id: "conflict", label: "SS7/SS6 conflict + uncertainty records", type: "transform" as const, subsystem: "inference", ports: { inputs: ["posterior"], outputs: ["ConflictRecord[]"] } },
  { id: "predict", label: "SS8 prediction", type: "transform" as const, subsystem: "belief", ports: { inputs: ["posterior"], outputs: ["predicted state"] } },
  { id: "voi", label: "SS11/SS9/SS10 decision risk / VOI", type: "decision" as const, subsystem: "adaptive", ports: { inputs: ["posterior", "prediction"], outputs: ["action ranking"] } },
  { id: "decide", label: "SS11 decision or request", type: "sink" as const, subsystem: "adaptive", ports: { inputs: ["action ranking"], outputs: ["decision | sensing request"] } },
  { id: "memory", label: "SS12 memory + SS13 audit", type: "store" as const, subsystem: "belief", ports: { inputs: ["decision", "posterior"], outputs: ["episode + audit entries"] } },
];

const flowEdges: DataFlowEdge[] = [
  { from: "raw", to: "validate", type: "data" },
  { from: "validate", to: "hash", type: "data" },
  { from: "hash", to: "retrans", type: "data" },
  { from: "retrans", to: "encode", type: "data" },
  { from: "encode", to: "assoc", type: "data" },
  { from: "assoc", to: "factors", type: "data" },
  { from: "factors", to: "dep", type: "data" },
  { from: "dep", to: "rel", type: "data" },
  { from: "rel", to: "flrbpf", type: "data" },
  { from: "flrbpf", to: "conflict", type: "data" },
  { from: "flrbpf", to: "predict", type: "data" },
  { from: "predict", to: "voi", type: "data" },
  { from: "conflict", to: "voi", type: "data" },
  { from: "voi", to: "decide", type: "data" },
  { from: "decide", to: "memory", type: "data" },
];

const neverFlow = [
  "filename-derived frame numbers into identity",
  "attention weights into evidence weights",
  "similarity scores into suppression decisions",
  "encoder confidence into reliability without calibration",
  "a predicted state into an observation record",
  "a smoothed marginal into a forward boundary checkpoint",
  "a repeated factor ID into a second posterior multiplication",
];

// --- A4: discrete assignment ------------------------------------------------

const assignmentDiagram = `
flowchart TB
    subgraph Input [One particle: N active entities, M detections]
        DET["detections D_1..D_M"]
        ENT["entities E_1..E_N"]
        BIRTH["private birth slots B_i (new identity, per detection)"]
        CLUT["private clutter slots C_i (per detection)"]
    end

    subgraph Matrix [Square cost matrix, R = N + 2M]
        SQ["rows: M detections + (N+M) dummies\ncols: N entities + M births + M clutter\none-to-one; dummy rows make it square"]
    end

    subgraph Partition ["Disjoint partition of the assignment mass (ADR-003)"]
        ADD["additive mass\ncost = Σ edge costs"]
        NONADD["non-additive mass\ncontains joint factor J(a)"]
    end

    subgraph Algos [Exactly one algorithm per mass]
        MURTY["Murty k-best\nmutually exclusive exclusions\nresidual bound tracks omitted mass"]
        BB["best-first branch-and-bound\nnodes = partial assignments\nL_cost(p) orders · U_sum(p) certificates"]
    end

    OUT["≤ assignment_cap = 64 unique assignments per parent\nK_actual = number actually enumerated (q_a = 1/K_actual)"]

    DET --> SQ
    ENT --> SQ
    BIRTH --> SQ
    CLUT --> SQ
    SQ --> ADD
    SQ --> NONADD
    ADD --> MURTY
    NONADD --> BB
    MURTY --> OUT
    BB --> OUT

    classDef inp fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    classDef mat fill:#a855f715,stroke:#a855f7,color:#f1f5f9;
    classDef part fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef alg fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    classDef out fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    class DET,ENT,BIRTH,CLUT inp;
    class SQ mat;
    class ADD,NONADD part;
    class MURTY,BB alg;
    class OUT out;
  `;

// --- A6: evidence and dependence -------------------------------------------

const dependenceDiagram = `
flowchart TB
    subgraph Compile [SS4 factor compilation]
        F["φ_g(x) = p_θ(E_g | x_scope(g), M_g)\nbinary: ℓ_g = log p(E_g|H=1) − log p(E_g|H=0)\nmulti-state: full likelihood vector retained"]
    end

    subgraph Group [SS5 dependence grouping]
        REL["verified relation + DependenceCertificate\n→ ONE joint likelihood φ_g for the group"]
        UNK["dependence = unknown, no certificate\n→ sensitivity model set required\nnever assumed independent"]
        NEUT["neutral factor + valid certificate\n(verified-untrusted) → contributes exactly 0"]
    end

    LEDGER["applied-factor ledger: factor_id + content hash\napplied once per belief version (AI-010)"]
    SS7["SS7 FL-RBPF applies each group once"]

    F --> REL
    F --> UNK
    F --> NEUT
    REL --> LEDGER
    UNK --> LEDGER
    NEUT --> LEDGER
    LEDGER --> SS7

    classDef comp fill:#a855f715,stroke:#a855f7,color:#f1f5f9;
    classDef grp fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef led fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef app fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    class F comp;
    class REL,UNK,NEUT grp;
    class LEDGER led;
    class SS7 app;
  `;

// --- A7: belief revision sequence ------------------------------------------

const revParticipants: SequenceParticipant[] = [
  { id: "Trigger", label: "Revision trigger (correction / refinement / re-identification)", type: "actor" as const, subsystem: "adaptive" as const },
  { id: "Ledger", label: "Factor ledger", type: "database" as const, subsystem: "evidence" as const },
  { id: "Ckpt", label: "Checkpoint store", type: "database" as const, subsystem: "inference" as const },
  { id: "SS7", label: "Belief engine (SS7)", type: "participant" as const, subsystem: "inference" as const },
  { id: "Audit", label: "Audit log (SS13)", type: "database" as const, subsystem: "belief" as const },
];

const revMessages: SequenceMessage[] = [
  { from: "Trigger", to: "Ledger", label: "new factor(s) arrive (exactly-once keyed by factor_id + hash)", type: "sync" as const },
  { from: "Ledger", to: "SS7", label: "factors not already in applied ledger", type: "return" as const },
  { from: "SS7", to: "Ckpt", label: "correction at epoch τ: restore checkpoint ≤ τ", type: "sync" as const },
  { from: "Ckpt", to: "SS7", label: "forward-filtering state at τ", type: "return" as const },
  { from: "SS7", to: "Ledger", label: "replay factors after τ through t — exclude superseded ids, include replacements", type: "sync" as const },
  { from: "SS7", to: "SS7", label: "contradiction? create ConflictRecord — posterior keeps modes", note: "never force a single mode", type: "sync" as const },
  { from: "SS7", to: "Audit", label: "write NEW belief version; old version remains in history", type: "async" as const },
  { from: "SS7", to: "Trigger", label: "revised posterior (confidence may drop — never suppressed)", type: "return" as const },
];

// --- A8: active perception flow ---------------------------------------------

const activePerceptionDiagram = `
flowchart TB
    CAND["candidate sensing action a\n(request image · move camera · longer exposure · other modality)"]
    PRED["SS8 outcome model:\nsample o ~ p(o | a, B)"]
    SHADOW["shadow belief B' per sample — no commit"]
    VOIE["ΔVOI(a) = current expected decision loss − expected posterior decision loss\nreport mean + interval; AI-002 OPEN"]
    GUARD{"guards"}
    P1["PROVISIONAL — outcome model uncalibrated"]
    P2["LOWER_BOUND_ONLY — inference INCOMPLETE"]
    P3["UNCERTAIN — interval crosses 0"]
    ASK{"ask?"}
    GO["sensing request: names the proposition to resolve\n≤ 2 consecutive active requests per episode"]
    SKIP["do not ask; record refusal (no silent retry)"]
    SAFE["safety constraints are never overridden by VOI"]

    CAND --> PRED --> SHADOW --> VOIE --> GUARD
    GUARD --> P1
    GUARD --> P2
    GUARD --> P3
    GUARD --> ASK
    ASK -->|"ΔVOI exceeds weighted cost + risk; interval excludes zero"| GO
    ASK -->|"benefit too small, uncertain, or budget exhausted"| SKIP
    SAFE -.-> ASK

    classDef step fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef calc fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef guard fill:#fbbf2415,stroke:#fbbf24,color:#f1f5f9;
    classDef dec fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    classDef safe fill:#64748b15,stroke:#64748b,color:#f1f5f9;
    class CAND,PRED,SHADOW step;
    class VOIE calc;
    class P1,P2,P3 guard;
    class ASK,GO,SKIP dec;
    class SAFE safe;
  `;

// --- A9: causal inference ----------------------------------------------------

const causalDiagram = `
flowchart TB
    REG["Structural Model Registry\nSCMs with supported_scope"]
    Q["causal query p(Y | do(X=x), E)"]
    SCOPE{"in supported_scope?"}
    OOS["OUT_OF_SCOPE — query not covered by any registered SCM"]
    SURGERY["graph surgery: replace structural equation of X with x\ntruncated factorization"]
    IDENT{"identification status"}
    IDE["IDENTIFIED — point answer"]
    PART["PARTIALLY_IDENTIFIED — bounds (report bounds, never a point)"]
    NID["NOT_IDENTIFIED — in scope, but no identifying variation"]
    COND["condition on E via belief/evidence interface"]
    VAL["claim-type evidence gate (CAUSAL_VALIDATION.md)"]

    REG --> Q --> SCOPE
    SCOPE -->|"no"| OOS
    SCOPE -->|"yes"| SURGERY --> IDENT
    IDENT --> IDE
    IDENT --> PART
    IDENT --> NID
    IDE --> COND
    PART --> COND
    COND --> VAL

    classDef reg fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    classDef step fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef st fill:#a855f715,stroke:#a855f7,color:#f1f5f9;
    classDef oos fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef val fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    class REG reg;
    class Q,SURGERY,COND step;
    class SCOPE,IDENT st;
    class IDE,PART,NID st;
    class OOS oos;
    class VAL val;
  `;

// --- A10: memory --------------------------------------------------------------

const memoryDiagram = `
flowchart TB
    subgraph Stores [SS12 memory stores]
        EPI["Episodic\nEpisodeRecord: time-indexed\nobservations · belief versions · decisions\nappend-only; corrections supersede"]
        SEM["Semantic\nconsolidated task knowledge"]
        PROC["Procedural\nlearned skills / parameters"]
        WS["World-state\nlatest belief snapshot + checkpoints\nvalid only for its belief_version\nprojection, never a second truth"]
    end

    AUDIT["SS13 audit ledger\nappend-only · survives compaction"]
    RET["retention policy governs deletion\ndeleted evidence cannot re-enter as a new witness"]

    subgraph Rules [Re-identification and restore]
        REID["re-identification = hypothesis + DependenceRecord\nverified_identity ONLY with a certificate\notherwise probabilistic association — never auto-merge"]
        RESTORE["restore: verify checkpoint hash → replay factors after it\nstale world-state record is invalidated, not merged"]
    end

    EPI -.->|"training curation, calibration outcomes"| AUDIT
    WS -.->|"compaction keeps ledger"| AUDIT
    Stores -.-> RET
    REID --> WS
    RESTORE --> WS

    classDef st fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    classDef aud fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef rul fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    class EPI,SEM,PROC,WS st;
    class AUDIT,RET aud;
    class REID,RESTORE rul;
  `;

// ---------------------------------------------------------------------------

export default function ArchitectureAtlas({ go }: { go: (p: string) => void }) {
  const statusSnapshot = getStatusSnapshot();
  return (
    <div className="mx-auto max-w-6xl px-5 pb-24 pt-8 sm:px-8">
      <div className="mb-8">
        <nav className="mb-4 flex flex-wrap items-center gap-2 text-xs text-slate-500">
          <span>Architecture Atlas</span>
          <span>/</span>
          <span>Ten concept areas</span>
        </nav>
        <h1 className="text-3xl font-semibold text-white sm:text-4xl">Architecture Atlas</h1>
        <p className="mt-2 max-w-3xl leading-7 text-slate-400">
          Technical diagrams for the ten core concept areas of RHAN-ATLAS. Every diagram is a
          labelled illustration with a stated purpose and authoritative sources; normative text lives in the linked
          blueprint documents. Implementation status is stated per section — a diagram never promotes a specified
          capability to an implemented one.
        </p>
      </div>

      {/* A1 */}
      <section id="a1">
        <SectionHeader
          n="1"
          title="Complete RHAN architecture"
          status="partial"
          purpose="Show the thirteen subsystems in their layers, who owns which state, and the two adaptation loops. Grounded in MASTER_SPECIFICATION.md §3–§5 and SUBSYSTEM_REGISTRY.md."
        />
        <IllustrationFigure
          title="RHAN layered architecture — SS1–SS13 (with dossier codes)"
          sourceRef="MASTER_SPECIFICATION.md §3–§5, 02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md, 02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md"
          caption="Takeaway: SS7 (FL-RBPF) is the sole posterior writer; encoders propose measurements, evidence engines compile calibrated factors with dependence grouping, and sensing (new acquisition ID) is strictly separated from re-computation."
          role="Diagram · not normative"
        >
          <div className="grid gap-3 md:grid-cols-2">
            {[
              {
                layer: "Layer 1 · Signal → Evidence",
                tone: "border-sky-500/40 bg-sky-500/5",
                badge: "text-sky-300",
                items: [
                  ["SS1 / ENC", "Sensors & Modality Encoders — typed detections & features with uncertainty"],
                  ["SS2 / OBM", "Observation Manager — validation, hashing, timestamps & provenance"],
                ],
              },
              {
                layer: "Layer 2 · Evidence Intelligence",
                tone: "border-violet-500/40 bg-violet-500/5",
                badge: "text-violet-300",
                items: [
                  ["SS3 / EAE", "Entity Association — discrete hypothesis assignment (Murty / B&B)"],
                  ["SS4 / EFC", "Evidence Factor Compiler — calibrated proposition-scoped likelihoods"],
                  ["SS5 / ERE", "Evidence Relationship — groups shared-source dependent views"],
                  ["SS6 / RUE", "Reliability & Uncertainty — sensor quality & calibration health"],
                ],
              },
              {
                layer: "Layer 3 · State, Prediction & Control",
                tone: "border-emerald-500/40 bg-emerald-500/5",
                badge: "text-emerald-300",
                items: [
                  ["SS7 / PBE", "Probabilistic Belief Engine (FL-RBPF) — sole posterior writer (512 particles + UKF)"],
                  ["SS8 / PWM", "Predictive World Model — forecasts state transitions & future observations"],
                  ["SS9 / APE", "Active Perception (VOI) — decides when to acquire a new camera view"],
                  ["SS10 / ACC", "Adaptive Computation (VOC) — allocates extra compute on existing frames"],
                  ["SS11 / DAS", "Decision & Action — emits decisions, ABSTAIN, or escalation"],
                  ["SS12 / MEM", "Memory Subsystem — episodic, semantic, world-state & uncertainty memory"],
                ],
              },
              {
                layer: "Layer 0 · Cross-Cutting Governance",
                tone: "border-slate-600/60 bg-slate-900/50",
                badge: "text-slate-300",
                items: [
                  ["SS13 / AUD", "Audit & Provenance — hash-chained ledger linking every decision back to raw bytes"],
                ],
              },
            ].map((grp) => (
              <div key={grp.layer} className={`rounded-lg border p-4 ${grp.tone}`}>
                <h4 className={`text-sm font-semibold ${grp.badge}`}>{grp.layer}</h4>
                <ul className="mt-2.5 space-y-2 text-xs leading-5 text-slate-300">
                  {grp.items.map(([code, desc]) => (
                    <li key={code} className="flex items-start gap-2">
                      <span className="shrink-0 rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300">
                        {code}
                      </span>
                      <span>{desc}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </IllustrationFigure>
        {/* Illustration: observation to belief flow */}
        <ObservationToBelief
          sourceRef="00_PROJECT_CHARTER/SYSTEM_IDENTITY.md, 02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md, 04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md, 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md"
          caption="Conceptual flow: Observation → Evidence Construction → Dependence & Reliability → Belief State → World State → Decision/Memory → Adaptive Acquisition (feedback). Illustration — not normative. Source documents are normative."
        />
        <ImplNote>
          <ul className="list-disc space-y-1.5 pl-5">
            <li>
              <span className="text-emerald-300">Implemented:</span> SS2 observation contracts, SS3 discrete association
              (Murty/B&B), SS4 factor contracts, SS7 FL-RBPF + SR-UKF (C1-verified), SS1 perception encoders (synthetic
              contract verification only).
            </li>
            <li>
              <span className="text-sky-300">Specified, not implemented:</span> SS8 world model, SS9/SS10 policies, SS11
              decision, SS12 memory, SS13 audit — target contracts only.
            </li>
            <li>
              Gate status is rendered live on the{" "}
              <button onClick={() => go("/fl-rbpf-spec")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
                FL-RBPF benchmark page
              </button>
              .
            </li>
          </ul>
        </ImplNote>
      </section>

      {/* Adaptive computation and decision control */}
      <AdaptiveComputationDecisionControl
        sourceRef="07_ADAPTIVE_INTELLIGENCE/ADAPTIVE_COMPUTATION.md, 07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md"
        caption="RHAN's adaptive computation and decision control loop: available computational budget → computational tasks competing for resources → allocation decisions (per ADR-008, sensing vs. computation budget distinction) → execution and resource consumption → updated computation state → budget exhaustion or insufficient evidence → resulting decision, abstention, or escalation. Mandatory non-skippable operations always execute first; adaptive operations (encoder tiers, relation sampling, world-model rollouts, MC-VOI vs. amortised policy) compete for remaining budget. Sensing budget allocates actions from A_acq; computation budget allocates adaptive operations from tiered FLOP model. Distinction between sensing and computation budgets preserved per ADR-008."
      />

      {/* A2 */}
      <section id="a2">
        <SectionHeader
          n="2"
          title="Subsystem dependencies and information flow"
          status="partial"
          purpose="The per-epoch data path from raw bytes to decision, with the flows that must never happen. Grounded in INFORMATION_FLOW.md."
        />
        <DataFlowDiagram
          title="Per-observation-epoch information flow"
          diagramId="atlas-info-flow"
          nodes={flowNodes}
          edges={flowEdges}
          caption="Order follows INFORMATION_FLOW.md §'Per observation epoch'. The retransmission decision implements ADR-004: payload equality + same acquisition id collapses to one witness; decoded-RGB equality with a different acquisition id keeps two records with unknown dependence."
          sourceRef="02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md"
        />
        <ImplNote>
          <p>
            <span className="font-semibold text-slate-200">Data that must never flow</span> (normative,{" "}
            <SourceLink file="02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md" go={go} />):
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-5">
            {neverFlow.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
          <p className="mt-2">
            Every record carries <code className="font-mono text-xs">schema_version</code>,{" "}
            <code className="font-mono text-xs">producer_version</code>, and where relevant{" "}
            <code className="font-mono text-xs">model_artifact_id</code> /{" "}
            <code className="font-mono text-xs">calibration_version</code> /{" "}
            <code className="font-mono text-xs">ontology_version</code>; downstream components reject incompatible major
            versions.
          </p>
        </ImplNote>
      </section>

      {/* A3 */}
      <section id="a3">
        <SectionHeader
          n="3"
          title="Visual perception pipeline"
          status="implemented"
          purpose="RGB to proposition-scoped likelihood factors with stage contracts. Grounded in IMAGE_TO_FACTOR_PIPELINE.md and VISUAL_ENCODER.md."
        />
        <ArchitectureDiagram
          title="Image-to-factor pipeline (Wave 3 contract-verified)"
          diagramId="atlas-perception"
          mermaidCode={`
flowchart LR
    RGB[("RGB observation")]
    PRE["preprocess\n3×518×518 · resize 518 · normalize\nno EXIF transpose unless declared"]
    ENC["ViT-B/14 multi-scale encoder\ntokens N×768"]
    OQ["object queries\n64×256 entity candidates"]
    HEADS["typed heads"]
    BOX["box: mean+logvar 4+4\nimage-plane Gaussian → UKF"]
    MASK["mask: logits 4×H/4 × W/4"]
    CAT["category: C+1 logits"]
    COL["color: K_c+1 logits"]
    VIS["visibility: 4 logits"]
    SCN["scene token: 256 — context only"]
    CAL["calibration map (versioned)"]
    PHI["likelihood factors φ_g\n(binary: log-likelihood ratio\nmulti-state: full vector)"]
    SS5["SS5 dependence grouping"]
    SS7["SS7 FL-RBPF"]

    RGB --> PRE --> ENC --> OQ --> HEADS
    HEADS --> BOX
    HEADS --> MASK
    HEADS --> CAT
    HEADS --> COL
    HEADS --> VIS
    ENC --> SCN
    OQ --> CAL --> PHI
    BOX --> PHI
    CAT --> PHI
    COL --> PHI
    VIS --> PHI
    PHI --> SS5 --> SS7

    classDef src fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    classDef enc fill:#a855f715,stroke:#a855f7,color:#f1f5f9;
    classDef heads fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef fac fill:#10b98115,stroke:#10b981,color:#f1f5f9;
    class RGB src;
    class PRE,ENC,OQ enc;
    class HEADS,BOX,MASK,CAT,COL,VIS,SCN heads;
    class CAL,PHI,SS5,SS7 fac;
          `}
          caption="Stage contracts (dimensions and consumers) are normative in IMAGE_TO_FACTOR_PIPELINE.md. Prohibited shortcuts: objectness as entity_present without the visibility model; softmax as likelihood without calibration; factors for propositions absent from visual-ontology-v1; double application on re-encode."
          sourceRef="03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md, 03_PERCEPTION/VISUAL_ENCODER.md"
        />
        <ImplNote>
          <p>
            Wave 3 code exists (<code className="font-mono text-xs">rhan_atlas/perception/</code>, 18 synthetic/contract
            tests, real DINOv2 adapter identity check) but <span className="text-amber-300">no trained real-data heads and
              no held-out evaluation: G5 is NOT RUN</span> under the G5-v2 draft contract and external blockers B-01…B-10.
            The mask-dimension garble flagged as AI-023 is fixed in the current header.
          </p>
        </ImplNote>
      </section>

      {/* A4 */}
      <section id="a4">
        <SectionHeader
          n="4"
          title="Discrete assignment inference"
          status="implemented"
          purpose="How detection-to-entity assignment hypotheses are enumerated, and how the two algorithms partition the assignment mass. Grounded in MURTY_ASSIGNMENT.md, BRANCH_AND_BOUND.md, ADR-003."
        />
        <ArchitectureDiagram
          title="Assignment enumeration: private slots, square matrix, disjoint partition"
          diagramId="atlas-assignment"
          mermaidCode={assignmentDiagram}
          caption="Each detection owns a private birth slot (a new identity) and a private clutter slot. Additive and non-additive masses are disjoint; mixing enumeration would double-count omitted residual mass (ADR-003)."
          sourceRef="05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md, 05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md"
        />
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <AuthoritativeEquation
            title="B&B: two different bounds"
            visualizationId="atlas-bb-bounds"
            file="05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md"
            anchor="## 3. Two different bounds"
            go={go}
            caption="L_cost orders the best-first search; U_sum certifies omitted probability mass. They are not interchangeable — pruning wording that conflates them is register AI-016."
            explanation={
              <>
                The optimization bound lower-bounds cost for K-best pruning; the probability-mass bound upper-bounds
                Ω-mass for the residual certificate. The production pruner compares the admissible{" "}
                <code className="font-mono text-xs">log_u_sum</code> against the floor — the implementation is consistent
                with the certificate semantics.
              </>
            }
          />
          <AuthoritativeEquation
            title="Residual omitted-mass certificate"
            visualizationId="atlas-bb-residual"
            file="MASTER_SPECIFICATION.md"
            anchor="Residual bound:"
            go={go}
            latex={String.raw`R_{ub} = (N_{\max} - K)\,\Omega_{K+1}, \qquad \varepsilon_{\text{tail}} \le \frac{R_{ub}}{Z_{\text{enum}} + R_{ub}}`}
            latexAnnotations={[
              { label: "enumerated mass", latex: String.raw`Z_{\text{enum}} = \sum_{a \in \text{enumerated}} \Omega(a)` },
              { label: "tail bound", latex: String.raw`\varepsilon_{\text{tail}}` },
            ]}
            caption="MASTER_SPECIFICATION.md §9. Ω_{K+1} is the mass of the (K+1)-best assignment; the bound scales the un-enumerated count by it."
          />
        </div>
        <ImplNote>
          <p>
            Implemented and audit-verified: murty_oracle_check (60 cases) and bb_residual_check (60 exhaustive + 48
            bounded) support gate G2. The birth-term placement in the normative cost is register AI-022 (open,
            owner decision).
          </p>
        </ImplNote>
      </section>

      {/* A5 */}
      <section id="a5">
        <SectionHeader
          n="5"
          title="FL-RBPF execution lifecycle"
          status="implemented"
          purpose="The fixed-lag window, boundary checkpoint, and the evidence each smoothing step may use. The full 8-step epoch lifecycle is benchmarked on the FL-RBPF page."
        />
        <ArchitectureDiagram
          title="Epoch and lag skeleton"
          diagramId="atlas-lag-skeleton"
          mermaidCode={`
flowchart LR
    subgraph Epoch [each epoch t]
        CANON["canonicalize O_t"] --> LOOP["per parent (×512):\npropagate → enumerate (≤64)\n→ sample → weight → UKF → categorical → evidence → emit"]
        LOOP --> NORM["normalize once (logsumexp)"]
        NORM --> ESS{"ESS < 256?"}
        ESS -->|"yes"| RES["systematic resample (once)"]
        ESS -->|"no"| LAGCHK{"lag full?"}
        RES --> LAGCHK
        LAGCHK -->|"yes + resampled"| MH["two MH sweeps on the retained lag"]
        LAGCHK -->|"no"| CKPT2["no rejuvenation; record reason"]
        MH --> CKPT["write forward-filtering checkpoint at τ\ndrop epochs < τ from live lag"]
        CKPT2 --> CKPT
        CKPT --> SMOOTH["smoothed marginals over retained lag\n(factors > τ only)"]
        SMOOTH --> SNAP["belief snapshot + audit + status"]
    end

    classDef step fill:#f59e0b15,stroke:#f59e0b,color:#f1f5f9;
    classDef dec fill:#ef444415,stroke:#ef4444,color:#f1f5f9;
    classDef ck fill:#06b6d415,stroke:#06b6d4,color:#f1f5f9;
    class CANON,LOOP,NORM,RES,MH,SMOOTH,SNAP,CKPT2 step;
    class ESS,LAGCHK dec;
    class CKPT ck;
          `}
          caption="Step order is normative in FL_RBPF_SPECIFICATION.md §1. The machine-readable companion reference resolves to the C1-C note and harness (register AI-011, resolved 2026-11-27)."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §1–2"
        />
        <div className="mt-4">
          <LagWindowSection />
        </div>
        <ImplNote>
          <p>
            Filter core implemented and C1-verified (UKF 1e-9, checkpoint process-restart, MH in supported domain);
            fixed-lag smoothing <span className="text-amber-300">PARTIAL</span>. Interactive walkthrough:{" "}
            <button onClick={() => go("/fl-rbpf-spec")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
              FL-RBPF benchmark page
            </button>
            .
          </p>
        </ImplNote>
      </section>

      {/* A6 */}
      <section id="a6">
        <SectionHeader
          n="6"
          title="Evidence and dependence handling"
          status="partial"
          purpose="How measurements become proposition-scoped factors, and how dependence decides between a joint likelihood, a sensitivity band, and certified neutrality. Grounded in EVIDENCE_FACTOR_MODEL.md and DEPENDENCE_MODEL.md."
        />
        <ArchitectureDiagram
          title="From factors to a single application at the belief engine"
          diagramId="atlas-dependence"
          mermaidCode={dependenceDiagram}
          caption="A factor is a likelihood, not a weight. Group members are combined through one joint likelihood before multiplication; unknown dependence demands a sensitivity model set — assuming independence is prohibited. Provenance grouping is not statistical dependence: predictive_validated and mechanism_identified are stored separately and neither implies the other."
          sourceRef="04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md, 04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md"
        />
        <div className="mt-4">
          <AuthoritativeEquation
            title="Factor definition and binary likelihood ratio"
            visualizationId="atlas-factor-def"
            file="04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md"
            anchor="A factor is a proposition-scoped likelihood"
            go={go}
            latex={String.raw`\varphi_g(x) = p_\theta(E_g \mid x_{\text{scope}(g)}, M_g), \qquad \ell_g = \log \frac{p(E_g \mid H{=}1, M_g)}{p(E_g \mid H{=}0, M_g)}`}
            caption="The relation_type vocabulary is {exact_duplicate, same_acquisition, same_session, same_source, shared_latent, near_duplicate, unknown}; production also emits same_content, which is absent from the normative enum (register AI-017, open)."
          />
        </div>
        <ImplNote>
          <p>
            Factor/record contracts implemented (Draft 2020-12 schemas, round-trip verified, Wave 1.1). The applied-factor
            ledger required by “applied once per belief version” has no schema yet (register AI-010, open); the
            uncertainty prose/schema mismatch is AI-006.
          </p>
        </ImplNote>
      </section>

      {/* A7 */}
      <section id="a7">
        <SectionHeader
          n="7"
          title="Belief revision and replay"
          status="specified"
          purpose="The four revision triggers and the checkpoint-based replay that keeps application exactly-once without numeric likelihood subtraction. Grounded in BELIEF_REVISION.md."
        />
        <SequenceDiagram
          title="Correction at epoch τ — checkpoint restore and replay"
          diagramId="atlas-belief-revision"
          participants={revParticipants}
          messages={revMessages}
          caption="Replay recomputes from the last checkpoint plus the affected factors; subtracting the old likelihood numerically is prohibited because it is unstable. Prohibited: editing a snapshot in place, deleting a superseded factor from the audit ledger, treating a refinement as an independent observation, retroactive revision from future smoothed marginals."
          sourceRef="06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md"
          autonumber
        />
        <BeliefRevision
          sourceRef="06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md"
          caption="Four normative revision triggers, checkpoint-restore replay, and the prohibited numeric-subtraction path."
        />

        <ImplNote>
          <p>
            Target contract (specified). The replay machinery it presumes exists in the C1-C checkpoint implementation
            (process-restart verified); the four revision triggers and ConflictRecord semantics are not yet implemented
            end-to-end.
          </p>
        </ImplNote>
      </section>

      {/* A8 */}
      <section id="a8">
        <SectionHeader
          n="8"
          title="Active perception"
          status="specified"
          purpose="The decision-theoretic VOI computation and its guards, separated from adaptive computation by budget and audit type. Grounded in ACTIVE_PERCEPTION.md and VALUE_OF_INFORMATION.md."
        />
        <ArchitectureDiagram
          title="Sensing-action evaluation loop"
          diagramId="atlas-active-perception"
          mermaidCode={activePerceptionDiagram}
          caption="A sensing action creates a genuinely new observation (new acquisition id); a computation action never does — enforced in the audit schema. VOI never overrides a safety constraint; refusals are recorded, not retried forever."
          sourceRef="07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md, 07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md"
        />
        {/* Active Perception Loop illustration */}
        <ActivePerceptionLoop
          sourceRef="07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md, 07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md"
          caption="RHAN's active perception loop: current belief state → uncertainty → candidate observations → expected loss reduction → new observation → evidence construction → belief revision. New evidence adds immutable ledger entries; computation never creates a witness. AI-002 remains open; acquisition requires positive expected loss reduction beyond weighted cost and risk, with an interval that excludes zero."
        />
        <div className="mt-4">
          <AuthoritativeEquation
            title="Expected loss reduction (AI-002 derived convention)"
            visualizationId="atlas-voi"
            file="07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md"
            anchor="## Decision-theoretic definition"
            go={go}
            latex={String.raw`\Delta\mathrm{VOI}(a) = \min_d \mathbb{E}_{S \mid B} L(d,S) - \mathbb{E}_{o \sim p(o \mid a, B)}\!\left[\min_d \mathbb{E}_{S \mid o, B} L(d,S)\right]`}
            latexAnnotations={[
              { label: "expected posterior decision loss", latex: String.raw`\mathbb{E}_{o}\left[\min_d \mathbb{E}_{S|o,B} L\right]` },
              { label: "current decision loss", latex: String.raw`\min_d \mathbb{E}_{S|B} L` },
              { label: "cost / risk weights", latex: String.raw`\lambda_c, \lambda_r` },
            ]}
            caption="The extracted block preserves the current 07 wording. The derived KaTeX rendering uses register AI-002's expected-loss-reduction convention: current expected decision loss minus expected posterior decision loss. AI-002 remains OPEN; this is not an approved amendment."
          />
        </div>
        <ImplNote>
          <p>
            Specified only — no VOI policy code exists. VOI under INCOMPLETE inference is LOWER_BOUND_ONLY; from an
            uncalibrated outcome model it is PROVISIONAL and cannot justify an autonomous action.
          </p>
        </ImplNote>
      </section>

      {/* A9 */}
      <section id="a9">
        <SectionHeader
          n="9"
          title="Causal inference"
          status="deferred"
          purpose="The do-intervention pipeline with its identification-status ladder and the evidence each claim type demands. Grounded in INTERVENTION_MODEL.md and CAUSAL_VALIDATION.md."
        />
        <ArchitectureDiagram
          title="Intervention query pipeline and identification statuses"
          diagramId="atlas-causal"
          mermaidCode={causalDiagram}
          caption="OUT_OF_SCOPE means no registered SCM covers the query; NOT_IDENTIFIED means the query is in scope but the registered SCM carries no identifying variation — they are distinct statuses (register AI-004). A placebo intervention must show no effect; hiding a failed placebo is prohibited."
          sourceRef="08_CAUSAL_REASONING/INTERVENTION_MODEL.md, 08_CAUSAL_REASONING/CAUSAL_VALIDATION.md"
        />
        <StructuralCausalReasoning
          sourceRef="08_CAUSAL_REASONING/INTERVENTION_MODEL.md, 08_CAUSAL_REASONING/CAUSAL_VALIDATION.md"
          caption="Identification-status gate (OUT_OF_SCOPE vs NOT_IDENTIFIED vs IDENTIFIED) and the four-tier causal claim-evidence ladder."
        />

        <ImplNote>
          <p>
            <span className="font-semibold text-slate-200">Required evidence by claim</span> (normative,{" "}
            <SourceLink file="08_CAUSAL_REASONING/CAUSAL_VALIDATION.md" go={go} />): association → held-out predictive
            likelihood; intervention effect → randomized/controlled intervention or justified natural experiment;
            counterfactual → identified SCM + validated abduction + sensitivity analysis; mechanism → ablation/intervention
            separating competing mechanisms. G9 is NOT RUN; the subsystem is deferred.
          </p>
        </ImplNote>
      </section>

      {/* A10 */}
      <section id="a10">
        <SectionHeader
          n="10"
          title="Memory and world modelling"
          status="specified"
          purpose="The memory stores, their relation to the audit ledger, and the restore/re-identification rules that keep memory a projection rather than a second truth. Grounded in 09_MEMORY/*."
        />
        <ArchitectureDiagram
          title="Memory stores, audit ledger, and restore rules"
          diagramId="atlas-memory"
          mermaidCode={memoryDiagram}
          caption="EntitySummary-like projections are never a competing truth. The fifth memory class (uncertainty/provenance) named in the v0.4 architecture has no document yet — register AI-005 (open)."
          sourceRef="09_MEMORY/EPISODIC_MEMORY.md, 09_MEMORY/WORLD_STATE_MEMORY.md, 09_MEMORY/SEMANTIC_MEMORY.md, 09_MEMORY/PROCEDURAL_MEMORY.md"
        />
        <ImplNote>
          <p>
            Specified only. The restore path it requires (hash verify + factor replay) is exercised by the C1-C checkpoint
            tests, but the memory subsystem itself is not implemented.
          </p>
        </ImplNote>
      </section>

      {/* Unified Memory Architecture illustration */}
      <UnifiedMemoryArchitecture
        sourceRef="09_MEMORY/EPISODIC_MEMORY.md, 09_MEMORY/SEMANTIC_MEMORY.md, 09_MEMORY/WORLD_STATE_MEMORY.md, 09_MEMORY/PROCEDURAL_MEMORY.md"
        caption="Four documented memory classes share one boundary: episodic records preserve history, while world-state and entity summaries are projections. Memory updates append ledger records; they do not modify model weights."
      />

      {/* Episodic and World-State Memory illustration */}
      <EpisodicWorldStateMemory
        sourceRef="09_MEMORY/EPISODIC_MEMORY.md, 09_MEMORY/SEMANTIC_MEMORY.md, 09_MEMORY/WORLD_STATE_MEMORY.md, 09_MEMORY/PROCEDURAL_MEMORY.md"
        caption="Episodic append-only store vs live world-state projection: immutable records with acquisition context alongside TTL-governed entity state."
      />

      {/* Memory Hierarchy illustration */}
      <MemoryHierarchy />

      {/* Continual Learning and Model Evolution illustration */}
      <ContinualLearningModelEvolution
        sourceRef="09_MEMORY/CONTINUAL_LEARNING.md, 10_TRAINING/CHECKPOINT_AND_MODEL_REGISTRY.md"
        caption="Continual learning and model evolution: scoped, versioned artifact updates with a registry, an explicit rollback path, and drift monitors that trigger revalidation rather than automatic retraining."
      />

      {/* A11 */}
      <section id="a11">
        <SectionHeader
          n="11"
          title="Acceptance gate dependencies"
          status="partial"
          purpose="Current gate outcomes and the difference between executing G5 and claiming cumulative G5 acceptance while G4 fails."
        />
        <GateDependency />
      </section>

      {/* A12 */}
      <section id="a12">
        <SectionHeader
          n="12"
          title="Training, calibration, and supervision"
          status="specified"
          purpose="Data-split isolation, model fitting, validation-only calibration, and the locked-test boundary from 10_TRAINING/*."
        />
        <TrainingDataFlow />

        {/* Supervision and Data Architecture illustration */}
        <SupervisionAndDataArchitecture />

        {/* Multi-Objective Training Architecture illustration */}
        <MultiObjectiveTrainingArchitecture />
      </section>

      <p className="mt-14 text-xs leading-6 text-slate-600">
        Status chips reflect{" "}
        <span className="font-mono">IMPLEMENTATION_STATUS.md</span> v{statusSnapshot.implementationVersion} and{" "}
        <span className="font-mono">14_VALIDATION/ACCEPTANCE_MATRIX.md</span> v{statusSnapshot.acceptanceVersion}. Diagrams are illustrations; where a diagram
        simplifies, the linked document is normative.
      </p>
    </div>
  );
}

function LagWindowSection() {
  return <LagWindowDiagram diagramId="atlas-lag-window" />;
}
