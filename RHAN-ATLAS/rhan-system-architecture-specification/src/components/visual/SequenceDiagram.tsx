import { ArchitectureDiagram, ArchitectureDiagramProps } from "./ArchitectureDiagram";

export interface SequenceDiagramProps extends Omit<ArchitectureDiagramProps, "mermaidCode"> {
  title: string;
  diagramId: string;
  participants: SequenceParticipant[];
  messages: SequenceMessage[];
  caption?: string;
  sourceRef?: string;
  autonumber?: boolean;
}

export interface SequenceParticipant {
  id: string;
  label: string;
  type?: "participant" | "actor" | "boundary" | "control" | "entity" | "database";
  subsystem?: keyof typeof import("./ArchitectureDiagram").SUBSYSTEM_COLORS;
  description?: string;
}

export interface SequenceMessage {
  from: string;
  to: string;
  label: string;
  type?: "sync" | "async" | "return" | "create" | "destroy";
  activation?: boolean;
  deactivation?: boolean;
  note?: string;
  notePosition?: "left" | "right" | "over";
}

const PARTICIPANT_TYPES = {
  participant: "participant",
  actor: "actor",
  boundary: "participant",
  control: "participant",
  entity: "participant",
  database: "participant",
} as const;

const MESSAGE_ARROWS = {
  sync: "->>",
  async: "-->>",
  return: "-->>",
  create: "->>",
  destroy: "->>",
} as const;

const MESSAGE_LABELS: Record<string, string> = {
  "raw_frames[t]": "raw frames at epoch t",
  multi_scale_features: "multi-scale features",
  "detections_2d, detections_3d": "2D and 3D detections",
  measurement_factors: "measurement factors",
  evidence_factors: "evidence factors",
  association_costs: "association costs",
  "k_best_assignments, residual_bounds": "k-best assignments and residual bounds",
  "particle_propagation + weight_update": "particle propagation and weight update",
  "resampling + MH_rejuvenation": "resampling and MH rejuvenation",
  "fixed_lag_smoothing(L)": "fixed-lag smoothing over lag L",
  "posterior_particles, marginals": "posterior particles and marginals",
  belief_state_update: "belief state update",
  sensing_actions: "sensing actions",
  compute_budget_allocation: "compute budget allocation",
};

/**
 * Mermaid's sequence-diagram grammar treats `;` as a statement separator and
 * `:` as the message delimiter. A label containing either is split into a
 * second, invalid statement ("...; trailing text"), which surfaces as a
 * parse error pointing at the *following* line. Normalize both.
 */
export function sanitizeSequenceText(value: string): string {
  return value
    .replace(/;\s*/g, ", ")
    .replace(/:\s*/g, " — ")
    .replace(/"/g, "'")
    .trim();
}

export function generateSequenceMermaidCode(
  participants: SequenceParticipant[],
  messages: SequenceMessage[],
  autonumber = false
): string {
  let code = "sequenceDiagram\n";
  if (autonumber) code += "  autonumber\n";

  for (const participant of participants) {
    const type = PARTICIPANT_TYPES[participant.type || "participant"];
    code += `  ${type} ${participant.id} as ${sanitizeSequenceText(participant.label)}\n`;
    if (participant.description) {
      code += `  note right of ${participant.id}: ${sanitizeSequenceText(participant.description)}\n`;
    }
  }

  for (const message of messages) {
    const arrow = MESSAGE_ARROWS[message.type || "sync"];
    const label = sanitizeSequenceText(MESSAGE_LABELS[message.label] ?? message.label);
    if (message.activation) code += `  activate ${message.to}\n`;
    if (message.note) {
      const note = sanitizeSequenceText(message.note);
      code += `  note ${message.notePosition || "right"} of ${message.from}: ${note}\n`;
    }
    code += `  ${message.from} ${arrow} ${message.to}: ${label}\n`;
    if (message.deactivation) code += `  deactivate ${message.from}\n`;
  }

  return code;
}

export function SequenceDiagram({
  title,
  diagramId,
  participants,
  messages,
  caption,
  sourceRef,
  clickableNodes,
  theme = "dark",
  autonumber = false,
}: SequenceDiagramProps) {
  const mermaidCode = generateSequenceMermaidCode(participants, messages, autonumber);

  return (
    <ArchitectureDiagram
      title={title}
      diagramId={diagramId}
      mermaidCode={mermaidCode}
      caption={caption}
      sourceRef={sourceRef}
      clickableNodes={clickableNodes}
      theme={theme}
    />
  );
}

// Standard participants for RHAN pipeline
export const STANDARD_PARTICIPANTS = {
  camera: {
    id: "Camera",
    label: "RGB Camera",
    type: "actor" as const,
    subsystem: "sensors" as const,
    description: "Fixed camera, synchronized epochs",
  },
  visualEncoder: {
    id: "VisualEncoder",
    label: "Visual Encoder",
    type: "participant" as const,
    subsystem: "perception" as const,
    description: "Multi-scale backbone + FPN",
  },
  detector: {
    id: "Detector",
    label: "Detector Heads",
    type: "participant" as const,
    subsystem: "perception" as const,
    description: "2D/3D detection heads",
  },
  measurementCompiler: {
    id: "MeasurementCompiler",
    label: "Measurement Compiler",
    type: "participant" as const,
    subsystem: "evidence" as const,
    description: "Detections → measurement factors",
  },
  evidenceCompiler: {
    id: "EvidenceCompiler",
    label: "Evidence Factor Compiler",
    type: "participant" as const,
    subsystem: "evidence" as const,
    description: "Reliability, dependence, calibration",
  },
  flrbpf: {
    id: "FLRBPF",
    label: "FL-RBPF Engine",
    type: "participant" as const,
    subsystem: "inference" as const,
    description: "Fixed-lag RBPF with Murty+B&B",
  },
  assignmentEnum: {
    id: "AssignmentEnum",
    label: "Assignment Enumerator",
    type: "participant" as const,
    subsystem: "inference" as const,
    description: "Murty k-best + Branch & Bound",
  },
  beliefEngine: {
    id: "BeliefEngine",
    label: "Belief Engine",
    type: "participant" as const,
    subsystem: "belief" as const,
    description: "Belief state, hypotheses, revision",
  },
  controlLoop: {
    id: "ControlLoop",
    label: "Computation Control Loop",
    type: "control" as const,
    subsystem: "adaptive" as const,
    description: "VOI-driven budget allocation",
  },
  worldState: {
    id: "WorldState",
    label: "Canonical World State",
    type: "database" as const,
    subsystem: "belief" as const,
    description: "Entities, tracks, identity, deps",
  },
};

// Common message sequences for RHAN pipeline stages
export const PIPELINE_MESSAGES = {
  // Perception frame processing
  perceptionFrame: [
    { from: "Camera", to: "VisualEncoder", label: "raw_frames[t]", type: "sync" as const },
    { from: "VisualEncoder", to: "Detector", label: "multi_scale_features", type: "sync" as const },
    { from: "Detector", to: "MeasurementCompiler", label: "detections_2d, detections_3d", type: "sync" as const },
  ],
  // Evidence compilation
  evidenceCompilation: [
    { from: "MeasurementCompiler", to: "EvidenceCompiler", label: "measurement_factors", type: "sync" as const },
    { from: "EvidenceCompiler", to: "FLRBPF", label: "evidence_factors", type: "sync" as const },
  ],
  // Inference step
  inferenceStep: [
    { from: "FLRBPF", to: "AssignmentEnum", label: "association_costs", type: "async" as const, activation: true },
    { from: "AssignmentEnum", to: "FLRBPF", label: "k_best_assignments, residual_bounds", type: "return" as const, deactivation: true },
    { from: "FLRBPF", to: "FLRBPF", label: "particle_propagation + weight_update", type: "sync" as const, note: "SR-UKF for continuous state", notePosition: "right" as const },
    { from: "FLRBPF", to: "FLRBPF", label: "resampling + MH_rejuvenation", type: "sync" as const },
    { from: "FLRBPF", to: "FLRBPF", label: "fixed_lag_smoothing(L)", type: "sync" as const, note: "Lag boundary checkpoint", notePosition: "right" as const },
  ],
  // Belief update
  beliefUpdate: [
    { from: "FLRBPF", to: "BeliefEngine", label: "posterior_particles, marginals", type: "sync" as const },
    { from: "BeliefEngine", to: "WorldState", label: "belief_state_update", type: "sync" as const },
  ],
  // Control loop
  controlLoop: [
    { from: "BeliefEngine", to: "ControlLoop", label: "uncertainty, hypotheses", type: "async" as const },
    { from: "ControlLoop", to: "ControlLoop", label: "VOI computation", type: "sync" as const, note: "Sensing vs compute tradeoff", notePosition: "right" as const },
    { from: "ControlLoop", to: "Camera", label: "sensing_actions", type: "return" as const },
    { from: "ControlLoop", to: "FLRBPF", label: "compute_budget_allocation", type: "return" as const },
  ],
};