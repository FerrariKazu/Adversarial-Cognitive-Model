import Markdown from "../components/Markdown";
import { DOCS } from "../lib/docs";
import { getGateRows, getStatusSnapshot } from "../lib/status";
import {
  ComponentTable,
  ArchitectureDiagram,
  DataFlowDiagram,
  SequenceDiagram,
  STANDARD_PARTICIPANTS,
  PIPELINE_MESSAGES,
  type ComponentTableRow,
  type DataFlowNode,
  type DataFlowEdge,
} from "../components/visual";
import { AuthoritativeEquation, SourceLink } from "../components/AuthoritativeEquation";
import { EssAnalyticPlot } from "../components/EssAnalyticPlot";
import { LagWindowDiagram } from "../components/LagWindowDiagram";
import { BeliefSnapshot } from "../components/illustration/BeliefSnapshot";
import { EvidenceRelationships } from "../components/illustration/EvidenceRelationships";
import { ValueOfInformation } from "../components/illustration/ValueOfInformation";
import { ImageToFactorPipeline } from "../components/illustration/ImageToFactorPipeline";
import { GateDependency } from "../components/illustration/GateDependency";
import {
  FlRBPFParticleLifecycle,
  MultiHypothesisDataAssociation,
  ImportanceWeightsESS,
  UKFEntityState,
  ResamplingMH,
  FixedLagSmoothing,
} from "../components/illustration";

// ---------------------------------------------------------------------------
// Live sources: the spec text and gate statuses are resolved from the embedded
// generated-docs bundle (regenerated on every `npm run build`), never
// hard-coded here.
// ---------------------------------------------------------------------------
const flrbpfDoc = DOCS.find((d) => d.file === "05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md");
const gateRows = getGateRows();
const statusSnapshot = getStatusSnapshot();

// Authoritative documents that own the equations formerly rendered here as
// hard-coded math visualizations.
const EQUATION_SOURCES: { title: string; file: string; note: string }[] = [
  { title: "IMPORTANCE_WEIGHTING.md", file: "05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md", note: "Target/proposal weight increment" },
  { title: "FL_RBPF_SPECIFICATION.md", file: "05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md", note: "Lifecycle, fixed lag, status, budgets, determinism" },
  { title: "RESAMPLING_AND_REJUVENATION.md", file: "05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md", note: "ESS rule and MH sweeps" },
  { title: "UKF_AND_CONTINUOUS_STATE.md", file: "05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md", note: "SR-UKF sigma points, α=0.9, β=2, κ=0" },
  { title: "FIXED_LAG_SMOOTHING.md", file: "05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md", note: "Reweighting with factors > τ" },
  { title: "BOUNDARY_CHECKPOINT.md", file: "05_PROBABILISTIC_INFERENCE/BOUNDARY_CHECKPOINT.md", note: "Forward-filtering boundary posterior" },
  { title: "MURTY_ASSIGNMENT.md", file: "05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md", note: "Additive k-best enumeration" },
  { title: "BRANCH_AND_BOUND.md", file: "05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md", note: "Non-additive residual bound" },
];

function docNum(file: string): string | undefined {
  return DOCS.find((d) => d.file === file)?.num;
}

// --- Diagram data (illustrations — see the labelled captions) --------------

const flrbpComponents: ComponentTableRow[] = [
  {
    component: "FL-RBPF Engine",
    responsibility: "Central posterior over discrete/continuous hypotheses via Fixed-Lag Rao-Blackwellized Particle Filter",
    inputs: ["evidence_factors", "prior_particles", "transition_model"],
    outputs: ["posterior_particles", "marginals", "smoothed_marginals", "inference_status"],
    dependencies: ["Assignment Enumerator", "SR-UKF", "Resampling", "MH Rejuvenation", "Fixed-Lag Smoothing"],
    authority: "L1_SPEC",
  },
  {
    component: "Assignment Enumerator",
    responsibility: "Enumerate k-best assignments via Murty (additive) or Branch-and-Bound (non-additive)",
    inputs: ["association_costs", "joint_factors"],
    outputs: ["k_best_assignments", "residual_bounds", "tail_bounds"],
    dependencies: ["Murty Algorithm", "Branch & Bound"],
    authority: "L1_SPEC",
  },
  {
    component: "SR-UKF",
    responsibility: "Square-root unscented Kalman filter for 8-D continuous state (geometry + motion)",
    inputs: ["measurement_geometry", "prior_mean", "prior_sqrt_cov"],
    outputs: ["updated_mean", "updated_sqrt_cov", "innovation"],
    dependencies: ["UKF Sigma Points", "Cholesky/QR"],
    authority: "L1_SPEC",
  },
  {
    component: "Resampling Engine",
    responsibility: "Systematic resampling when ESS < 256; weight equalization",
    inputs: ["candidate_particles", "normalized_weights", "rng_stream"],
    outputs: ["resampled_particles", "ancestry_map", "ess_audit"],
    dependencies: ["RNG: resampling_uniform"],
    authority: "L1_SPEC",
  },
  {
    component: "MH Rejuvenation",
    responsibility: "Two Metropolis-Hastings sweeps over full lag (iff lag full AND resampled)",
    inputs: ["lag_particles", "lag_factors", "rng_streams"],
    outputs: ["rejuvenated_particles", "acceptance_rates"],
    dependencies: ["RNG: mh_reassignment, mh_swap"],
    authority: "L1_SPEC",
  },
  {
    component: "Boundary Checkpoint",
    responsibility: "Forward-filtering posterior at lag boundary; persistence & restore",
    inputs: ["lag_particles", "discrete_history", "model_versions"],
    outputs: ["checkpoint_blob", "content_sha256"],
    dependencies: ["JSON + NPZ persistence", "atomic write + fsync"],
    authority: "L1_SPEC",
  },
  {
    component: "Fixed-Lag Smoother",
    responsibility: "Reweight trajectories using only factors with epoch > tau",
    inputs: ["lag_particles", "lag_factors", "boundary_checkpoint"],
    outputs: ["smoothed_marginals", "diversity_flags"],
    dependencies: ["Boundary Checkpoint"],
    authority: "L1_SPEC",
  },
];

const flrbpArchitecture = `
flowchart TB
    subgraph Perception [Perception Layer]
        Camera[("Camera Sensors")]
        Encoder["Visual Encoder\nMulti-scale backbone + FPN"]
        Detector["Detector Heads\n2D/3D detections"]
    end

    subgraph Evidence [Evidence Layer]
        MeasComp["Measurement Compiler\nDetections → Factors"]
        EvidComp["Evidence Factor Compiler\nReliability, Dependence, Calibration"]
    end

    subgraph Inference [Probabilistic Inference Layer]
        FLRBPF["FL-RBPF Engine\n512 particles × 30-epoch lag"]
        AssignEnum["Assignment Enumerator\nMurty k-best + B&B"]
        SRUKF["SR-UKF\n8-D continuous state"]
        Resample["Resampling Engine\nSystematic, ESS<256"]
        MH["MH Rejuvenation\n2 sweeps, lag full + resampled"]
        Smooth["Fixed-Lag Smoother\nFactors > tau only"]
        Checkpoint["Boundary Checkpoint\nForward filtering posterior"]
    end

    subgraph Belief [Belief Layer]
        BeliefEngine["Belief Engine\nBelief state, hypotheses"]
        WorldState[("Canonical World State\nEntities, tracks, identity")]
    end

    Camera --> Encoder
    Encoder --> Detector
    Detector --> MeasComp
    MeasComp --> EvidComp
    EvidComp --> FLRBPF

    FLRBPF <--> AssignEnum
    FLRBPF <--> SRUKF
    FLRBPF --> Resample
    Resample -.->|lag full| MH
    MH -.->|lag full| Checkpoint
    Checkpoint --> Smooth
    Smooth --> FLRBPF
    FLRBPF --> BeliefEngine
    BeliefEngine --> WorldState

    classDef perception fill:#06b6d415,stroke:#06b6d4,stroke-width:2px,color:#f1f5f9;
    classDef evidence fill:#a855f715,stroke:#a855f7,stroke-width:2px,color:#f1f5f9;
    classDef inference fill:#f59e0b15,stroke:#f59e0b,stroke-width:2px,color:#f1f5f9;
    classDef belief fill:#10b98115,stroke:#10b981,stroke-width:2px,color:#f1f5f9;

    class Camera,Encoder,Detector perception;
    class MeasComp,EvidComp evidence;
    class FLRBPF,AssignEnum,SRUKF,Resample,MH,Smooth,Checkpoint inference;
    class BeliefEngine,WorldState belief;
  `;

const lifecycleNodes: DataFlowNode[] = [
  {
    id: "canonicalize",
    label: "1. Canonicalize O_t",
    type: "transform" as const,
    subsystem: "evidence",
    ports: { inputs: ["raw_observations"], outputs: ["canonical_O_t", "provenance", "dependence"] },
  },
  {
    id: "parent_loop",
    label: "2. Parent Loop (×512)",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["prior_particles", "canonical_O_t"], outputs: ["candidate_particles"] },
  },
  {
    id: "propagate",
    label: "2a. Propagate",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["particle", "transition_prior"], outputs: ["propagated_particle"] },
  },
  {
    id: "enumerate",
    label: "2b. Enumerate (cap=64)",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["detections", "particle"], outputs: ["assignments", "tail_bound"] },
  },
  {
    id: "sample",
    label: "2c. Sample Assignment",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["enumerated_set"], outputs: ["sampled_assignment"] },
  },
  {
    id: "weight",
    label: "2d. Weight Increment",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["particle", "assignment", "measurements"], outputs: ["log_weight_inc"] },
  },
  {
    id: "ukf_update",
    label: "2e. UKF Update",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["geometry_meas", "prior_state"], outputs: ["updated_state"] },
  },
  {
    id: "categorical",
    label: "2f. Categorical Update",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["prior_cat"], outputs: ["posterior_cat"] },
  },
  {
    id: "evidence_apply",
    label: "2g. Apply Evidence",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["dependent_groups"], outputs: ["evidence_weights"] },
  },
  {
    id: "emit",
    label: "2h. Emit Child",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["updated_particle"], outputs: ["candidate_child"] },
  },
  {
    id: "normalize",
    label: "3. Normalize (logsumexp)",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["candidate_weights"], outputs: ["normalized_weights"] },
  },
  {
    id: "ess",
    label: "4. ESS Check",
    type: "decision" as const,
    subsystem: "inference",
    ports: { inputs: ["normalized_weights"], outputs: ["resample_flag", "ess_value"] },
  },
  {
    id: "resample",
    label: "4. Resample (if ESS<256)",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["candidates", "weights"], outputs: ["retained_particles"] },
  },
  {
    id: "mh",
    label: "5. MH Rejuvenation",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["lag_particles", "lag_factors"], outputs: ["rejuvenated_particles"] },
  },
  {
    id: "checkpoint",
    label: "6. Boundary Checkpoint",
    type: "store" as const,
    subsystem: "inference",
    ports: { inputs: ["retained_particles"], outputs: ["checkpoint_blob"] },
  },
  {
    id: "smooth",
    label: "7. Smooth Marginals",
    type: "transform" as const,
    subsystem: "inference",
    ports: { inputs: ["lag_particles", "factors_>tau"], outputs: ["smoothed_marginals"] },
  },
  {
    id: "snapshot",
    label: "8. Belief Snapshot",
    type: "sink" as const,
    subsystem: "belief",
    ports: { inputs: ["smoothed_marginals", "status"], outputs: ["belief_snapshot"] },
  },
];

const lifecycleEdges: DataFlowEdge[] = [
  { from: "canonicalize", to: "parent_loop", type: "data" },
  { from: "parent_loop", to: "propagate", type: "data" },
  { from: "propagate", to: "enumerate", type: "data" },
  { from: "enumerate", to: "sample", type: "data" },
  { from: "sample", to: "weight", type: "data" },
  { from: "weight", to: "ukf_update", type: "data" },
  { from: "ukf_update", to: "categorical", type: "data" },
  { from: "categorical", to: "evidence_apply", type: "data" },
  { from: "evidence_apply", to: "emit", type: "data" },
  { from: "emit", to: "normalize", type: "data" },
  { from: "normalize", to: "ess", type: "data" },
  { from: "ess", to: "resample", label: "ESS < 256", type: "data" },
  { from: "ess", to: "checkpoint", label: "lag full", type: "data" },
  { from: "resample", to: "mh", label: "lag full", type: "data" },
  { from: "checkpoint", to: "smooth", type: "data" },
  { from: "smooth", to: "snapshot", type: "data" },
  { from: "resample", to: "checkpoint", label: "no resample", type: "data" },
];

// The end-to-end sequence is published as two consecutive phases. Ten
// lifelines in one Mermaid sequence render 3,400 units wide, so the labels
// shrink below reading size. Splitting at the evidence_factors boundary keeps
// every message while each phase stays legible without horizontal scrolling.
const pipelineParticipantsAcquisition = [
  STANDARD_PARTICIPANTS.camera,
  STANDARD_PARTICIPANTS.visualEncoder,
  STANDARD_PARTICIPANTS.detector,
  STANDARD_PARTICIPANTS.measurementCompiler,
  STANDARD_PARTICIPANTS.evidenceCompiler,
];

const pipelineParticipantsInference = [
  STANDARD_PARTICIPANTS.flrbpf,
  STANDARD_PARTICIPANTS.assignmentEnum,
  STANDARD_PARTICIPANTS.beliefEngine,
  STANDARD_PARTICIPANTS.worldState,
  STANDARD_PARTICIPANTS.controlLoop,
];

const pipelineMessagesAcquisition = [
  ...PIPELINE_MESSAGES.perceptionFrame,
  ...PIPELINE_MESSAGES.evidenceCompilation,
];

const pipelineMessagesInference = [
  ...PIPELINE_MESSAGES.inferenceStep,
  ...PIPELINE_MESSAGES.beliefUpdate,
  ...PIPELINE_MESSAGES.controlLoop,
];

const resampleMhDiagram = `
flowchart TD
    subgraph Resampling [Resampling Step]
        ESS[("ESS = 1/Σw̃²")]
        Check{ESS < 256?}
        NoResample["No resample\nretain 512 candidates"]
        Systematic["Systematic Resampling\nu ~ U(0, 1/512)"]
        Uniform["Uniform weights\nancestry preserved"]
    end

    subgraph MH [MH Rejuvenation Step]
        LagFull{lag full?}
        Skip1["MH_SKIPPED_LAG_NOT_FULL"]
        Skip2["MH_SKIPPED_NO_RESAMPLE"]
        Sweep1["Sweep 1: 0.7 reassignment\n0.15 swap, 0.15 perturb"]
        Sweep2["Sweep 2: same mixture"]
        Accept["Acceptance rate recorded"]
    end

    ESS --> Check
    Check -->|No| NoResample
    Check -->|Yes| Systematic
    Systematic --> Uniform
    Uniform --> LagFull
    NoResample --> LagFull
    LagFull -->|No| Skip1
    LagFull -->|Yes| Sweep1
    Skip1 --> Skip2
    Skip2 -->|resampled?| Sweep1
    Sweep1 --> Sweep2
    Sweep2 --> Accept

    classDef decision fill:#ef444415,stroke:#ef4444,stroke-width:2px,color:#f1f5f9;
    classDef process fill:#f59e0b15,stroke:#f59e0b,stroke-width:2px,color:#f1f5f9;
    classDef skip fill:#64748b15,stroke:#64748b,stroke-width:2px,color:#f1f5f9;

    class Check,LagFull decision;
    class Systematic,Uniform,Sweep1,Sweep2,Accept process;
    class NoResample,Skip1,Skip2 skip;
          `;

// ---------------------------------------------------------------------------

export default function FlRBPFSpec({ go }: { go: (p: string) => void }) {
  const openDoc = (file: string) => {
    const num = docNum(file);
    if (num) go(`/doc/${num}`);
  };

  return (
    <div className="mx-auto max-w-6xl px-5 pb-24 pt-8 sm:px-8">
      {/* Header */}
      <div className="mb-8">
        <nav className="mb-4 flex flex-wrap items-center gap-2 text-xs text-slate-500">
          <span>Quality Benchmark</span>
          <span>/</span>
          <span>FL-RBPF Specification</span>
          <span className="ml-auto flex items-center gap-3">
            <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300">
              Acceptance Matrix v{statusSnapshot.acceptanceVersion} · {statusSnapshot.acceptanceDate}
            </span>
          </span>
        </nav>
        <h1 className="text-3xl font-semibold text-white sm:text-4xl">FL-RBPF Specification</h1>
        <p className="mt-2 max-w-3xl leading-7 text-slate-400">
          An annotated view of RHAN's Fixed-Lag Rao-Blackwellized Particle Filter. The specification and gate status come from
          the deterministic bundle generated by <code className="rounded bg-slate-800 px-1.5 text-cyan-200">npm run build</code>.
          Diagrams are labelled illustrations; the linked source documents remain normative.
        </p>
        {!flrbpfDoc && (
          <p className="mt-3 rounded-lg border border-amber-500/50 bg-amber-500/10 px-3 py-2 text-sm text-amber-300">
            The live FL_RBPF_SPECIFICATION.md was not found in the embedded bundle — regenerate with{" "}
            <code>npm run docs:index</code>.
          </p>
        )}
      </div>

      {/* Live gate status derived from the embedded acceptance matrix */}
      <section id="gate-status" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          1. Gate Status — derived from the embedded ACCEPTANCE_MATRIX.md
        </h2>
        {gateRows.length > 0 ? (
          <>
            <GateDependency />
            <p className="mt-3 text-sm text-slate-500">
              G3 is a protocol PASS (C1, 2026-11-27). G4 is a measured FAIL against the proposed thresholds; see the post-C1-C
              report <code className="font-mono text-xs">g4_flrbpf_kl_report_after_c1c.json</code>. The gate states above come
              from Acceptance Matrix v{statusSnapshot.acceptanceVersion}.
            </p>
          </>
        ) : (
          <p className="text-sm text-amber-300">Acceptance matrix not found in the embedded bundle — run npm run docs:index.</p>
        )}
      </section>

      {/* C1 verification status */}
      <section id="c1-status" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          2. C1 Verification Status
        </h2>
        <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-6 text-sm leading-7 text-slate-300">
          <ul className="list-disc space-y-2 pl-5">
            <li>C1-A UKF: <span className="text-emerald-300">PASS</span> (1e-9 tolerance).</li>
            <li>C1-B contracts: <span className="text-emerald-300">PASS</span>.</li>
            <li>C1-C checkpoint (process-restart): <span className="text-emerald-300">PASS</span>.</li>
            <li>C1-C MH rejuvenation: <span className="text-emerald-300">PASS</span> in the supported domain, after the
              constant-target defect found by the G4 forensic pass was fixed.</li>
            <li>
              C1-C fixed-lag smoothing: <span className="text-amber-300">PARTIAL</span> — verified only in a restricted
              independent-smoother domain (T=2 KL median 0.00625, p95 0.12075; 16 missing exact entities in 80 epoch
              comparisons). It is not a full smoothing PASS.
            </li>
          </ul>
          <p className="mt-4 text-slate-500">
            Authoritative record:{" "}
            <button onClick={() => openDoc("05_PROBABILISTIC_INFERENCE/WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
              WAVE_02_C1_C_CHECKPOINT_MH_SMOOTHER.md
            </button>
            {" · "}
            <button onClick={() => openDoc("14_VALIDATION/WAVE_02_C1_G4_FORENSIC_REPORT.md")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
              WAVE_02_C1_G4_FORENSIC_REPORT.md
            </button>
            {" · "}
            <button onClick={() => openDoc("14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
              ARCHITECTURAL_INCONSISTENCY_REGISTER.md
            </button>
          </p>
        </div>
      </section>

      {/* Illustration: architecture */}
      <section id="architecture" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          3. Architecture Diagram — FL-RBPF Internal Architecture
          <span className="ml-3 align-middle text-xs font-normal text-slate-500">illustration — not normative</span>
        </h2>
        <ArchitectureDiagram
          title="FL-RBPF Internal Architecture"
          diagramId="flrbp-arch"
          mermaidCode={flrbpArchitecture}
          caption="Simplified illustration of the four-layer structure: Perception → Evidence → Probabilistic Inference (FL-RBPF) → Belief. The normative contract is the embedded source document below."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md, 02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md"
        />
      </section>

      {/* Illustration: component table */}
      <section id="components" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          4. Component Table — FL-RBPF Subsystem Components
          <span className="ml-3 align-middle text-xs font-normal text-slate-500">illustration — not normative</span>
        </h2>
        <ComponentTable
          title="FL-RBPF Subsystem Components"
          rows={flrbpComponents}
          caption="Illustrative component schema: Component | Responsibility | Inputs | Outputs | Dependencies | Authority Level. Normative definitions live in the embedded source document and its companion docs."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md, 05_PROBABILISTIC_INFERENCE/POPULATION_AND_BUDGETS.md"
        />
      </section>

      {/* Illustration: lifecycle data flow */}
      <section id="dataflow" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          5. Data Flow Diagram — One-Epoch Lifecycle
          <span className="ml-3 align-middle text-xs font-normal text-slate-500">illustration — not normative</span>
        </h2>
        <DataFlowDiagram
          title="FL-RBPF One-Epoch Lifecycle Data Flow"
          diagramId="flrbp-lifecycle-flow"
          nodes={lifecycleNodes}
          edges={lifecycleEdges}
          caption="Illustration of the normative 8-step lifecycle. The binding step order is §1 of the embedded source document; no diagram may reorder it."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §1"
        />
      </section>

      {/* Illustration: pipeline sequence */}
      <section id="sequence" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          6. Sequence Diagram — End-to-End Pipeline
          <span className="ml-3 align-middle text-xs font-normal text-slate-500">illustration — not normative</span>
        </h2>
        <p className="mb-6 max-w-[74ch] leading-[1.75] text-slate-300">
          One epoch is shown as two consecutive phases. Phase A carries an observation to the
          evidence factors; Phase B carries those factors through inference, belief update and the
          control loop. The split is a drawing choice — the message set and the order are the ones
          in the source documents.
        </p>
        <SequenceDiagram
          title="Phase A — Acquisition and evidence construction"
          diagramId="flrbp-pipeline-seq-acquisition"
          participants={pipelineParticipantsAcquisition}
          messages={pipelineMessagesAcquisition}
          caption="Frame → encoder → detector heads → measurement factors → evidence factors. The measurement compiler emits measurements; the evidence compiler emits factors."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md, 02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md"
          autonumber
        />
        <div className="h-8" />
        <SequenceDiagram
          title="Phase B — Inference, belief update and control loop"
          diagramId="flrbp-pipeline-seq-inference"
          participants={pipelineParticipantsInference}
          messages={pipelineMessagesInference}
          caption="Evidence factors → assignment and particle update → belief state → canonical world state → sensing and compute allocation. The control loop returns sensing actions to the camera."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md, 02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md"
          autonumber
        />
      </section>

      {/* Image-to-factor pipeline */}
      <ImageToFactorPipeline
        sourceRef="03_PERCEPTION/IMAGE_TO_FACTOR_PIPELINE.md, 03_PERCEPTION/VISUAL_ENCODER.md, 04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md"
        caption="From RGB observation to calibrated, proposition-scoped likelihood factors and dependence groups. SS7 applies each factor once; encoder confidence is not a posterior."
      />

      {/* Evidence relationships */}
      <EvidenceRelationships
        sourceRef="04_OBSERVATION_AND_EVIDENCE/COMPLEMENTARITY.md,04_OBSERVATION_AND_EVIDENCE/DEPENDENCE_MODEL.md,04_OBSERVATION_AND_EVIDENCE/CONFLICT_MODEL.md,04_OBSERVATION_AND_EVIDENCE/EVIDENCE_FACTOR_MODEL.md,04_OBSERVATION_AND_EVIDENCE/RELIABILITY_AND_QUALITY.md,04_OBSERVATION_AND_EVIDENCE/PROVENANCE_AND_DUPLICATES.md"
        caption="Dependence, redundancy, complementarity, and contradiction are different relationships. Unknown dependence is not independence, and a scene relation is not an evidence-dependence class."
      />

      {/* Value of information */}
      <ValueOfInformation />

      {/* Technical walkthrough */}
      <section id="walkthrough" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          7. Technical Walkthrough — one epoch, step by step
        </h2>
        <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-6 text-sm leading-7 text-slate-300">
          <ol className="list-decimal space-y-3 pl-5">
            <li>
              <span className="font-semibold text-slate-100">Canonicalize O_t.</span> Schema-invalid records are rejected
              before inference; exact retransmissions (payload equality + same acquisition id, ADR-004) collapse to one
              witness; provenance and dependence records are compiled. Nothing downstream may see a duplicate as a second
              witness.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Parent loop (k = 1..512).</span> Each parent propagates
              existence/motion/birth/death and categorical state under the transition prior, enumerates at most 64 unique
              assignments (Murty for additive mass, B&B for non-additive; disjoint partition, ADR-003), samples exactly one
              assignment uniformly from the enumerated set, computes the single log-weight increment, updates each
              associated/birth SR-UKF with its geometry measurement, updates categorical posteriors, applies each dependent
              evidence group once, and emits exactly one candidate child.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Normalize once.</span> logsumexp over the complete epoch
              batch. There is no per-factor or per-assignment normalization — a factor is applied once per belief version.
            </li>
            <li>
              <span className="font-semibold text-slate-100">ESS check.</span> ESS = 1/Σw̃² on normalized weights; if
              ESS &lt; 256 (0.5 × N_retained), one systematic resample with a single uniform draw; otherwise none. ESS
              outside [1, N] is a NUMERICAL failure, not a trigger.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Rejuvenation gate.</span> Two MH sweeps run only if the lag is
              full AND this epoch resampled; otherwise the skip reason (MH_SKIPPED_NO_RESAMPLE / MH_SKIPPED_LAG_NOT_FULL)
              is recorded. Resampling equalizes weights; MH is a state-space move — distinct mechanisms.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Boundary checkpoint.</span> If the lag is full, the
              forward-filtering posterior at τ = t − L + 1 is written, epochs &lt; τ leave the live lag, and the window
              slides to [τ, t]. L = 30 epochs, capped at 2.0 s capture time.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Smoothed marginals.</span> The retained lag is reweighted
              using only factors with epoch &gt; τ; factors at or before τ are already inside w_τ. Ancestry loss is counted
              in the audit; unique-ancestor counts feed the diversity flag.
            </li>
            <li>
              <span className="font-semibold text-slate-100">Snapshot and audit.</span> Belief snapshot with version
              increment, audit entries, and InferenceStatus. INCOMPLETE is a first-class output — a decision computed from
              it must report the reason and may not claim the omitted-mass guarantee.
            </li>
          </ol>
          <p className="mt-4 text-slate-400">
            Source: <SourceLink file="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md" go={go} /> §1 (normative step
            order) and the companion sections below. The machine-readable lifecycle companion reference resolves to the C1-C
            implementation note and the <code className="font-mono text-xs">verify_runtime_lifecycle.py</code> harness —
            register AI-011, resolved 2026-11-27.
          </p>
        </div>
        <div className="mt-6">
          <FlRBPFParticleLifecycle
            sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §1"
            caption="8-step FL-RBPF epoch lifecycle from observation arrival through snapshot and audit emission."
          />
        </div>
      </section>

      {/* BeliefSnapshot conceptual illustration */}
      <BeliefSnapshot
        sourceRef="06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md, MASTER_SPECIFICATION.md §9, 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §10"
        caption="Conceptual architecture: BeliefSnapshot fields organized into core inference state, derived/representational fields, assessment, and provenance. Critical: entities is a projection, not a second source of truth. Illustration — not normative."
      />

      {/* Importance weighting and ESS */}
      <section id="math-weight-ess" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          8. Importance Weighting and ESS
        </h2>
        <div className="space-y-4">
          <AuthoritativeEquation
            title="Target density π_k"
            visualizationId="flrbp-target"
            file="05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md"
            anchor="The **target** is:"
            go={go}
            caption="One target, one proposal: the target multiplies the assignment prior, transition/birth prior, categorical transition, existence history prior, detector-mark channel, geometry channels, clutter channel, and the proposition channels φ_g."
          />
          <AuthoritativeEquation
            title="The single importance-weight equation"
            visualizationId="flrbp-weight"
            file="05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md"
            anchor="The single importance-weight equation is:"
            go={go}
            latex={String.raw`\log w_t^{(k)} = \log w_{t-1}^{(k)} + \log \pi_k(a, x, c, \Gamma) - \log q_k(a, x, c)`}
            latexAnnotations={[
              { label: "target", latex: String.raw`\pi_k(a,x,c,\Gamma)` },
              { label: "proposal", latex: String.raw`q_k(a,x,c) = q_a(a)\, q_x(x \mid x_{t-1}, a)\, q_c(c \mid c_{t-1})` },
            ]}
            explanation={
              <>
                Under the bootstrap proposal the transition and categorical terms cancel exactly against the prior, leaving
                the expanded increment (assignment prior + detector-mark + geometry + clutter + proposition channels +
                existence-history prior − log q_a). The operational profile sets{" "}
                <code className="font-mono text-xs">q_a(a) = 1/K_actual</code> over the enumerated assignments — the
                correction is exactly <code className="font-mono text-xs">log K_actual</code>, never{" "}
                <code className="font-mono text-xs">log N_max</code>.
                <span className="mt-2 block rounded-lg border border-amber-500/40 bg-amber-500/5 p-3 text-amber-200/90">
                  <span className="font-semibold">Production variant (register AI-007, derivation D.2):</span> the shipped
                  filter uses the <em>posterior</em> as the assignment proposal, so the increment collapses to{" "}
                  <code className="font-mono text-xs">log w_t = log w_(t−1) + log Z_t</code> with the Γ term retained
                  inside the target — algebraically equivalent to the form above (derivation D.2 in{" "}
                  <SourceLink file="14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md" go={go} />). The docstring in{" "}
                  <code className="font-mono text-xs">inference/weights.py</code> still describes the uniform proposal and
                  is stale. Both forms target the same posterior; neither may be mixed with a different proposal in one
                  run without a new ADR.
                </span>
              </>
            }
          />
          <AuthoritativeEquation
            title="Normalization and the ESS identity"
            visualizationId="flrbp-ess-eq"
            file="05_PROBABILISTIC_INFERENCE/IMPORTANCE_WEIGHTING.md"
            anchor="## 4. Normalization"
            go={go}
            latex={String.raw`\log Z = \text{logsumexp}_k \log w_t^{(k)}, \quad \tilde w_t^{(k)} = e^{\log w_t^{(k)} - \log Z}, \quad \text{ESS} = \frac{1}{\sum_k (\tilde w_t^{(k)})^2}, \; 1 \le \text{ESS} \le N`}
            latexAnnotations={[
              { label: "resample trigger", latex: String.raw`\text{ESS} < 0.5\,N \; (= 256)` },
              { label: "depletion", latex: String.raw`\text{ESS} \le 1 + 10^{-9} \text{ or all } -\infty` },
            ]}
            explanation={
              <>
                Weights live in float64 log space with a max-shifted logsumexp; the floor for storage is audited and never
                used to claim a mass bound. ESS is a pure function of the weight distribution: the exact identity
                ESS = N/(1+CV²) links the trigger to weight concentration —
              </>
            }
          />
          <EssAnalyticPlot diagramId="flrbp-ess-plot" />
          <ImportanceWeightsESS
            sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §1"
            caption="Importance weight normalization, effective sample size (ESS), and degeneracy threshold."
          />
        </div>
      </section>

      {/* SR-UKF */}
      <section id="math-ukf-edu" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          9. Square-Root UKF — continuous state
        </h2>
        <div className="space-y-4">
          <AuthoritativeEquation
            title="8-D image-plane state"
            visualizationId="flrbp-ukf-state"
            file="05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md"
            anchor="State dimension `n=8`:"
            go={go}
            latex={String.raw`x = [\,u,\; v,\; \log w,\; \log h,\; \dot u,\; \dot v,\; (\log w)^{\cdot},\; (\log h)^{\cdot}\,]^{\top}`}
            caption="(u,v) is the box centre in pixels; w,h positive dimensions; velocities in pixels/second and log-size units/second. Metric 3D and moving-camera pose are out of scope (UNSUPPORTED_METRIC_GEOMETRY)."
          />
          <AuthoritativeEquation
            title="Non-negative-covariance sigma-point parameter set"
            visualizationId="flrbp-ukf-params"
            file="05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md"
            anchor="The blueprint commits to a non-negative-covariance"
            go={go}
            latex={String.raw`\lambda = \alpha^2 (n + \kappa) - n = -1.52, \quad W_c^0 = \frac{\lambda}{n+\lambda} + 1 - \alpha^2 + \beta = 1.9554 > 0, \quad W_c^i = W_m^i = \frac{1}{2(n+\lambda)} = 0.07716 > 0`}
            latexAnnotations={[
              { label: "mean weight W_m^0 (negative is allowed)", latex: String.raw`W_m^0 = \frac{\lambda}{n+\lambda} = -0.2346` },
              { label: "scaling", latex: String.raw`c = \sqrt{n + \lambda} = 2.5456` },
            ]}
            explanation={
              <>
                The standard scaled-UKF choice (α = 1e-3) drives the central covariance weight to ≈ −999996, which cannot
                enter a QR factorization. The committed set (α = 0.9, β = 2, κ = 0, n = 8) keeps every covariance weight
                non-negative, so the square-root update needs no signed QR. W_m⁰ is negative and legal: the mean is a
                direct weighted sum, and mean weights never enter the covariance QR. The filter stores (m, S) with
                P = SSᵀ, S lower triangular — never P alone.
              </>
            }
          />
          <AuthoritativeEquation
            title="Damped transition model"
            visualizationId="flrbp-ukf-transition"
            file="MASTER_SPECIFICATION.md"
            anchor="Continuous state:"
            go={go}
            caption="F(Δt) block form with d(Δt)=exp(−λΔt), g(Δt)=(1−d)/λ, λ=ln2/2.0; UKF parameters n=8, α=0.9, β=2, κ=0 (ADR-012). The old α=0.98 damping is removed."
          />
          <UKFEntityState
            sourceRef="05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md"
            caption="8-D SR-UKF continuous entity state vector and square-root covariance propagation."
          />
        </div>
      </section>

      {/* Murty and B&B */}
      <section id="math-murty-edu" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          10. Discrete Assignment — Murty k-best and Branch-and-Bound
        </h2>
        <div className="space-y-4">
          <AuthoritativeEquation
            title="Assignment variables and the square matrix"
            visualizationId="flrbp-murty-vars"
            file="05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md"
            anchor="## 2. Square cost matrix"
            go={go}
            latex={String.raw`R = N + 2M`}
            latexAnnotations={[
              { label: "rows", latex: String.raw`M \text{ detections} + (N{+}M) \text{ dummies}` },
              { label: "columns", latex: String.raw`N \text{ entities} + M \text{ births} + M \text{ clutter}` },
            ]}
            explanation={
              <>
                Each detection maps to exactly one of: an active entity, its own private birth slot (a new identity — not a
                shared birth column), or its own private clutter slot. Dummy rows square the matrix so Hungarian/Murty
                applies. M = 0 is legal and yields the single empty assignment. The birth term&apos;s placement inside the
                normative cost is register AI-022 (open).
              </>
            }
          />
          <AuthoritativeEquation
            title="B&B node algebra and the two bounds"
            visualizationId="flrbp-bb-algebra"
            file="05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md"
            anchor="## 2. Node and notation"
            go={go}
            latex={String.raw`s(a) = s_{\text{add}}(a) + J(a) + \text{const}, \quad U_{\text{sum}}(p) \ge \sum_{a \in C(p)} \Omega(a)`}
            latexAnnotations={[
              { label: "joint (non-additive) factor", latex: String.raw`J(a)` },
              { label: "completions of partial assignment p", latex: String.raw`C(p)` },
            ]}
            caption="L_cost(p) lower-bounds cost for K-best pruning; U_sum(p) upper-bounds probability mass for the residual certificate. Register AI-016: pruning wording that conflates them could corrupt the certificate — the production pruner compares admissible log-mass, consistent with the certificate semantics."
          />
          <MultiHypothesisDataAssociation
            sourceRef="05_PROBABILISTIC_INFERENCE/MURTY_ASSIGNMENT.md, 05_PROBABILISTIC_INFERENCE/BRANCH_AND_BOUND.md"
            caption="Multi-hypothesis data association: Murty k-best vs branch-and-bound with residual probability-mass bound."
          />
        </div>
      </section>

      {/* Resampling and MH */}
      <section id="algo-resample" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          11. Resampling and MH Rejuvenation
        </h2>
        <ArchitectureDiagram
          title="Resampling & MH Rejuvenation Algorithm Flow"
          diagramId="flrbp-resample-mh"
          mermaidCode={resampleMhDiagram}
          caption="Resampling (systematic, one uniform draw) and MH rejuvenation (two sweeps, 70/15/15 proposal mixture) are distinct steps. MH runs IFF lag is full AND epoch resampled."
          sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §1, 05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md §1-3"
        />
        <div className="mt-4 space-y-4">
          <AuthoritativeEquation
            title="Resampling trigger and method"
            visualizationId="flrbp-resample-eq"
            file="05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md"
            anchor="## 1. Resampling"
            go={go}
            latex={String.raw`\text{ESS} = \frac{1}{\sum_k (w^{(k)})^2} < 0.5 \times N_{\text{retained}} \; (256), \qquad u \sim U\!\left(0, \tfrac{1}{N_{\text{retained}}}\right)`}
            caption="After the complete epoch batch is incorporated and normalized once. At most once per epoch, never between factors or assignment candidates. ESS ≥ 256 → no resampling; ESS outside [1, N] is NUMERICAL."
          />
          <AuthoritativeEquation
            title="MH proposal probability — full proposal set"
            visualizationId="flrbp-mh-q"
            file="05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md"
            anchor="## 4. Proposal probability"
            go={go}
            latex={String.raw`q(p \to p') = \sum_{m \in F(p)\,:\, m(p)=p'} q(m \mid p), \qquad \alpha = \min\!\left(1, \frac{\pi(p')\, q(p' \to p)}{\pi(p)\, q(p \to p')}\right)`}
            latexAnnotations={[
              { label: "feasible moves", latex: String.raw`F(p)` },
              { label: "sweep mixture", latex: String.raw`0.7 \text{ reassign} + 0.3 \text{ swap}` },
            ]}
            explanation={
              <>
                Moves that produce the same destination are summed — using only the selected move&apos;s probability breaks
                detailed balance when multiple moves lead to the same state (a documented bug class). The reassignment move
                is non-symmetric (destination counts differ), the swap is symmetric. π is the approximate target of the lag
                state given the factors already applied — <span className="text-amber-300">not the full posterior</span>.
                Two sweeps per rejuvenation event; a rejected move leaves the particle unchanged.
              </>
            }
          />
        </div>
        <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/30 p-6 text-sm leading-7 text-slate-300">
          <p className="font-semibold text-slate-200">Current-epoch vs retained-lag mechanisms — do not conflate:</p>
          <ul className="mt-2 list-disc space-y-2 pl-5">
            <li>
              <span className="text-slate-200">Current-epoch assignment sampling</span> is part of particle propagation: one
              uniform draw from the enumerated assignment set (step 2c). It is not MH.
            </li>
            <li>
              <span className="text-slate-200">Retained-lag MH rejuvenation</span> runs only when the lag is full AND the
              epoch resampled (step 5). C1-C verified it in its supported domain.
            </li>
            <li>
              <span className="text-slate-200">Fixed-lag smoothing</span> (step 7) reweights the retained lag with factors
              epoch &gt; τ only; the boundary checkpoint at τ is the forward-filtering posterior. C1-C status is PARTIAL,
              restricted to an independent-smoother-supported domain (see §2 above).
            </li>
          </ul>
          <div className="mt-6">
            <ResamplingMH
              sourceRef="05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md §4-5"
              caption="Systematic resampling and retained-lag Metropolis-Hastings rejuvenation."
            />
          </div>
        </div>
      </section>

      {/* Fixed-lag smoothing */}
      <section id="math-smoothing-edu" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          12. Fixed-Lag Smoothing
        </h2>
        <LagWindowDiagram diagramId="flrbp-lag-window" />
        <div className="mt-4 space-y-4">
          <AuthoritativeEquation
            title="Smoothed marginal at epoch τ"
            visualizationId="flrbp-smoothing-eq"
            file="05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md"
            anchor="## Smoothed marginal"
            go={go}
            latex={String.raw`p(S_\tau \mid O_{1:t}) \approx \sum_k w_{t|\tau}^{(k)}\, \delta_{S_\tau^{(k)}}, \qquad \log w_{t|\tau}^{(k)} = \log w_\tau^{(k)} + \sum_{u=\tau+1}^{t} \log p\!\left(O_u \mid S_u^{(k)}, \ldots\right)`}
            latexAnnotations={[
              { label: "factors ≤ τ", latex: String.raw`\text{already inside } w_\tau \text{ — not re-applied}` },
              { label: "normalization", latex: String.raw`\text{per } \tau` },
            ]}
            explanation={
              <>
                Only factors in (τ, t] enter the smoothing reweight. If a particle&apos;s ancestor at τ is not in the stored
                lag, the trajectory is invalid for that τ, excluded, and counted in the audit. Ancestry-based smoothing
                degenerates as t − τ grows: when unique ancestors at τ fall below N/10 the marginal is flagged{" "}
                <code className="font-mono text-xs">LOW_DIVERSITY</code> and must not back a confident decision. Note this
                is a <em>different</em> LOW_DIVERSITY definition from the post-resample diversity flag — see the failure
                table below (register AI-008).
              </>
            }
          />
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/5 p-5 text-sm leading-7 text-amber-100/90">
            <p className="font-semibold">Verification status (do not overstate):</p>
            <p className="mt-1">
              C1-C checkpoint restore is PASS (process-restart); C1-C MH rejuvenation is PASS in its supported domain;
              C1-C fixed-lag smoothing is <span className="font-semibold">PARTIAL</span> — verified only in a
              restricted independent-smoother-supported domain (T=2 KL median 0.00625, p95 0.12075; 16 missing exact
              entities in 80 epoch comparisons). The restricted smoothing reference and the two documented
              LOW_DIVERSITY definitions are register items AI-019 and AI-008; both remain open pending owner decisions.
            </p>
          </div>
          <FixedLagSmoothing
            sourceRef="05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md"
            caption="Fixed-lag smoothing window, boundary checkpoint at τ = t − L + 1, and ancestry tracking."
          />
        </div>
      </section>

      {/* Failure conditions and limitations */}
      <section id="failures" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          13. Failure Conditions and Limitations
        </h2>
        <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-6">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="bg-slate-900 text-slate-200">
                  <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-300">Condition</th>
                  <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-300">Definition (authoritative)</th>
                  <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-300">Consequence</th>
                </tr>
              </thead>
              <tbody className="text-slate-300">
                {[
                  [
                    "INCOMPLETE (first-class)",
                    "state = INCOMPLETE with reason ASSIGNMENT_TAIL | NO_ADMISSIBLE_BOUND | PARTICLE_DEPLETION | NUMERICAL | BUDGET",
                    "decision must report the reason; omitted-mass guarantee may not be claimed",
                  ],
                  [
                    "PARTICLE_DEPLETION",
                    "ESS ≤ 1 + 1e-9, or all weights −inf",
                    "inference has failed statistically; not recoverable by resampling",
                  ],
                  [
                    "NUMERICAL",
                    "ESS < 1 (impossible for normalized weights) or ESS > N",
                    "numerical failure, explicitly not depletion",
                  ],
                  [
                    "ASSIGNMENT_TAIL",
                    "enumeration stopped at cap; residual bound reported separately",
                    "tail bound is never folded into the particle weight",
                  ],
                  [
                    "LOW_DIVERSITY (post-resample flag)",
                    "spec: unique_discrete_histories / N_retained < 0.05; implementation: unique < max(1, int(0.1·N)) — register AI-008, definitions disagree",
                    "diversity flag, not a depletion failure; forces abstention or a stated limitation",
                  ],
                  [
                    "LOW_DIVERSITY (smoothing degeneracy)",
                    "unique ancestors at τ < N/10 (FIXED_LAG_SMOOTHING.md)",
                    "smoothed marginal must not back a confident decision",
                  ],
                  [
                    "BUDGET",
                    "assignment/search-node/computation budgets exhausted",
                    "status reports the budget field; no silent truncation",
                  ],
                ].map(([cond, def, cons]) => (
                  <tr key={cond} className="border-t border-slate-800/80 even:bg-slate-900/30 align-top">
                    <td className="px-3 py-2.5 font-medium text-slate-100">{cond}</td>
                    <td className="px-3 py-2.5 text-slate-400">{def}</td>
                    <td className="px-3 py-2.5 text-slate-400">{cons}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-5 grid gap-3 text-sm leading-7 text-slate-300">
            <p>
              <span className="font-semibold text-slate-100">Measured gate status (2026-11-27):</span> G3 PASS (protocol);
              G4 <span className="text-rose-300">FAIL measured</span> against the proposed thresholds (post-C1-C: T=1
              per-detection KL median 0.008564 / p95 0.081028; T=2 median 0.108933 / p95 0.913161; support failures 1872
              and 396); C1-C smoothing PARTIAL; G5 NOT RUN. A passing build of this portal is not evidence against any of
              these.
            </p>
            <p>
              <span className="font-semibold text-slate-100">Open normative conflicts that touch this filter:</span>{" "}
              importance-weight proposal contract (AI-007, D.2), LOW_DIVERSITY definitions (AI-008), boundary-checkpoint
              vs lag-wide MH ordering (AI-018), smoothing reweight under-specification (AI-019), birth-term placement
              (AI-022), source-authority clause comparison incomplete (U-01, Amendments 1.2/1.3 absent), and the
              unversioned content hash (U-10, ADR-004). Live register:{" "}
              <SourceLink file="14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md" go={go} />.
            </p>
            <p>
              <span className="font-semibold text-slate-100">Not working today (do not assume otherwise):</span> real-data
              perception evaluation (G5), belief-revision triggers end-to-end, active-perception/VOI policies, causal
              inference (deferred), memory subsystem. The benchmark page documents their specified contracts — specified
              capability ≠ implemented capability.
            </p>
          </div>
        </div>
      </section>

      {/* Authoritative equation sources — index */}
      <section id="equations" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          14. Equations — Authoritative Sources (index)
        </h2>
        <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-6">
          <p className="text-sm leading-7 text-slate-400">
            This page previously rendered hard-coded copies of the importance-weight, ESS, SR-UKF, fixed-lag-smoothing, Murty,
            and B&B equations. Those copies drifted from the authoritative documents (for example, they still described a
            uniform assignment proposal, while the implementation uses the posterior proposal with{" "}
            <code className="font-mono text-xs">log w = log Z</code> — register AI-007, derivation D.2). The hard-coded
            renders were replaced by the render-time extraction used in sections 8–12; this index lists the owning
            documents:
          </p>
          <div className="mt-4 overflow-hidden rounded-lg border border-slate-800">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="bg-slate-900 text-slate-200">
                  <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-300">Document</th>
                  <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-300">Owns</th>
                  <th className="px-3 py-2 text-right text-xs font-semibold uppercase tracking-wide text-slate-300">Portal link</th>
                </tr>
              </thead>
              <tbody>
                {EQUATION_SOURCES.map((s) => {
                  const num = docNum(s.file);
                  return (
                    <tr key={s.file} className="border-t border-slate-800/80 even:bg-slate-900/30">
                      <td className="px-3 py-2 font-mono text-xs text-slate-200">{s.title}</td>
                      <td className="px-3 py-2 text-slate-400">{s.note}</td>
                      <td className="px-3 py-2 text-right">
                        {num ? (
                          <button onClick={() => go(`/doc/${num}`)} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">
                            open doc {num}
                          </button>
                        ) : (
                          <span className="text-slate-600">not in bundle</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Live source document */}
      <section id="source" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          Source Document — FL-RBPF Specification (live embedded copy)
        </h2>
        {flrbpfDoc ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-6">
            <p className="mb-4 text-xs text-slate-500">
              Rendered from <code className="font-mono">{flrbpfDoc.file}</code> as embedded at build time; manifest digest{" "}
              <code className="font-mono text-[10px]">{flrbpfDoc.manifestHash ? flrbpfDoc.manifestHash.slice(0, 16) + "…" : "not in manifest"}</code>.
              Verify against <button onClick={() => go("/manifest")} className="max-w-full break-all text-left text-cyan-300 underline decoration-dotted hover:text-cyan-200">MANIFEST.sha256</button>.
            </p>
            <Markdown source={flrbpfDoc.content} />
          </div>
        ) : (
          <p className="rounded-lg border border-amber-500/50 bg-amber-500/10 px-3 py-2 text-sm text-amber-300">
            FL_RBPF_SPECIFICATION.md is not in the embedded bundle. Run <code>npm run docs:index</code> and rebuild.
          </p>
        )}
      </section>

      {/* Component inventory */}
      <section id="inventory" className="mb-16">
        <h2 className="mb-4 mt-12 border-b border-slate-800 pb-2 text-2xl font-semibold tracking-tight text-white">
          Visual Component Inventory — Quality Benchmark Summary
        </h2>
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/30">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="bg-slate-900 text-slate-200">
                <th className="whitespace-nowrap px-3 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-300">#</th>
                <th className="whitespace-nowrap px-3 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-300">Component Type</th>
                <th className="whitespace-nowrap px-3 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-300">Title</th>
                <th className="whitespace-nowrap px-3 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-300">Status</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["1", "Gate status strip (live parse)", "Embedded ACCEPTANCE_MATRIX gate chips", "Replaces hard-coded gate claims"],
                ["2", "Status panel", "C1 verification (incl. PARTIAL smoothing)", "Traceable to VERIFICATION_LOG v2.2"],
                ["3", "ArchitectureDiagram", "FL-RBPF Internal Architecture", "Illustration, labelled"],
                ["4", "ComponentTable", "FL-RBPF Subsystem Components", "Illustration, labelled"],
                ["5", "DataFlowDiagram", "One-Epoch Lifecycle", "Illustration, labelled"],
                ["6", "SequenceDiagram ×2", "End-to-End Pipeline (Phase A + Phase B)", "Illustration, labelled"],
                ["7", "Walkthrough (prose)", "One epoch, step by step", "From FL_RBPF_SPECIFICATION §1"],
                ["8", "AuthoritativeEquation + EssAnalyticPlot", "Importance weighting and ESS", "Render-time extraction; analytic identity plot"],
                ["9", "AuthoritativeEquation", "SR-UKF state and parameter set", "Render-time extraction"],
                ["10", "AuthoritativeEquation", "Murty variables + B&B bounds", "Render-time extraction"],
                ["11", "ArchitectureDiagram + AuthoritativeEquation", "Resampling and MH", "Trigger, full proposal set, acceptance"],
                ["12", "LagWindowDiagram + AuthoritativeEquation", "Fixed-lag smoothing", "Window semantics + PARTIAL status"],
                ["13", "Failure table", "Failure conditions and limitations", "InferenceStatus, AI-008, measured gates"],
                ["14", "Source-links index", "Equations — authoritative sources", "Owning documents"],
                ["15", "Live Markdown", "Embedded FL_RBPF_SPECIFICATION.md", "Single source of truth"],
              ].map(([n, type, title, status]) => (
                <tr key={n} className="border-b border-slate-800/80 even:bg-slate-900/30">
                  <td className="px-3 py-2.5 font-mono text-cyan-200">{n}</td>
                  <td className="px-3 py-2.5 text-slate-200">{type}</td>
                  <td className="px-3 py-2.5 text-slate-300">{title}</td>
                  <td className="px-3 py-2.5 text-xs text-slate-400">{status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-sm text-slate-500">
          Each visual component is a reusable React component in{" "}
          <code className="rounded bg-slate-800 px-1.5 text-cyan-200">src/components/visual/</code>. Diagrams are illustrations
          with explicit captions; normative content flows only from the embedded manifest-backed bundle, and stale snapshots are
          impossible because <code className="rounded bg-slate-800 px-1.5 text-cyan-200">npm run build</code> regenerates it.
        </p>
      </section>
    </div>
  );
}
