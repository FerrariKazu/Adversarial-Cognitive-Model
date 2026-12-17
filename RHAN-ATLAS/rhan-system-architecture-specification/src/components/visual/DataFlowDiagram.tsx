import { ArchitectureDiagram, ArchitectureDiagramProps, getSubsystemColor } from "./ArchitectureDiagram";

export interface DataFlowDiagramProps extends Omit<ArchitectureDiagramProps, "mermaidCode"> {
  title: string;
  diagramId: string;
  nodes: DataFlowNode[];
  edges: DataFlowEdge[];
  caption?: string;
  sourceRef?: string;
}

export interface DataFlowNode {
  id: string;
  label: string;
  type: "source" | "transform" | "sink" | "store" | "decision";
  subsystem?: keyof typeof import("./ArchitectureDiagram").SUBSYSTEM_COLORS;
  ports?: { inputs: string[]; outputs: string[] };
  metadata?: Record<string, string>;
}

export interface DataFlowEdge {
  from: string;
  to: string;
  label?: string;
  type?: "data" | "control" | "async" | "feedback";
  latency?: string;
  bandwidth?: string;
}

const EDGE_STYLES = {
  data: "-->",
  control: "-.->",
  async: "==>",
  feedback: "-->",
} as const;

function escapeMermaidLabel(value: string): string {
  return value.replace(/"/g, "#quot;").replace(/\n/g, "<br/>");
}

function shapedNode(node: DataFlowNode, label: string): string {
  const escaped = escapeMermaidLabel(label);
  if (node.type === "source") return `${node.id}(["${escaped}"])`;
  if (node.type === "sink") return `${node.id}[["${escaped}"]]`;
  if (node.type === "store") return `${node.id}[("${escaped}")]`;
  if (node.type === "decision") return `${node.id}{"${escaped}"}`;
  return `${node.id}["${escaped}"]`;
}

export function generateMermaidCode(nodes: DataFlowNode[], edges: DataFlowEdge[]): string {
  let code = "flowchart LR\n";

  for (const node of nodes) {
    const color = node.subsystem ? getSubsystemColor(node.subsystem) : "#64748b";
    let label = node.label;
    if (node.ports) {
      const lines = [
        node.label,
        node.ports.inputs.length > 0 ? `IN: ${node.ports.inputs.join(", ")}` : "",
        node.ports.outputs.length > 0 ? `OUT: ${node.ports.outputs.join(", ")}` : "",
      ].filter(Boolean);
      label = lines.join("<br/>");
    }
    code += `  ${shapedNode(node, label)}\n`;
    code += `  style ${node.id} fill:${color}15,stroke:${color},stroke-width:1.5px,color:#f1f5f9\n`;
  }

  for (const edge of edges) {
    const style = EDGE_STYLES[edge.type || "data"];
    const details = [edge.label, edge.latency, edge.bandwidth].filter(Boolean).join("<br/>");
    code += `  ${edge.from} ${style}${details ? `|${escapeMermaidLabel(details)}|` : ""} ${edge.to}\n`;
  }

  code += "\n  classDef default font-family:ui-sans-serif,system-ui,sans-serif;\n";
  return code;
}

export function DataFlowDiagram({
  title,
  diagramId,
  nodes,
  edges,
  caption,
  sourceRef,
  clickableNodes,
  theme = "dark",
}: DataFlowDiagramProps) {
  const mermaidCode = generateMermaidCode(nodes, edges);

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

// Helper to create standard subsystem nodes
export const STANDARD_NODES = {
  // Perception
  visualEncoder: {
    id: "visualEncoder",
    label: "Visual Encoder",
    type: "transform" as const,
    subsystem: "perception" as const,
    ports: {
      inputs: ["raw_frames"],
      outputs: ["multi_scale_features"],
    },
  },
  detector: {
    id: "detector",
    label: "Detector Heads",
    type: "transform" as const,
    subsystem: "perception" as const,
    ports: {
      inputs: ["multi_scale_features"],
      outputs: ["detections_2d", "detections_3d"],
    },
  },

  // Evidence
  measurementCompiler: {
    id: "measurementCompiler",
    label: "Measurement Compiler",
    type: "transform" as const,
    subsystem: "evidence" as const,
    ports: {
      inputs: ["detections_2d", "detections_3d", "calibration"],
      outputs: ["measurement_factors"],
    },
  },
  evidenceCompiler: {
    id: "evidenceCompiler",
    label: "Evidence Factor Compiler",
    type: "transform" as const,
    subsystem: "evidence" as const,
    ports: {
      inputs: ["measurement_factors", "reliability", "dependence"],
      outputs: ["evidence_factors"],
    },
  },

  // Inference
  flrbpf: {
    id: "flrbpf",
    label: "FL-RBPF Engine",
    type: "transform" as const,
    subsystem: "inference" as const,
    ports: {
      inputs: ["evidence_factors", "prior_particles"],
      outputs: ["posterior_particles", "marginals"],
    },
  },
  assignmentEnumerator: {
    id: "assignmentEnumerator",
    label: "Assignment Enumerator (Murty + B&B)",
    type: "transform" as const,
    subsystem: "inference" as const,
    ports: {
      inputs: ["association_costs"],
      outputs: ["k_best_assignments", "residual_bounds"],
    },
  },

  // Belief
  beliefEngine: {
    id: "beliefEngine",
    label: "Belief Engine",
    type: "transform" as const,
    subsystem: "belief" as const,
    ports: {
      inputs: ["posterior_particles", "marginals", "events"],
      outputs: ["belief_state", "hypotheses"],
    },
  },

  // Adaptive
  controlLoop: {
    id: "controlLoop",
    label: "Computation Control Loop",
    type: "decision" as const,
    subsystem: "adaptive" as const,
    ports: {
      inputs: ["budget", "voi", "uncertainty"],
      outputs: ["sensing_actions", "compute_allocation"],
    },
  },

  // Stores
  particleStore: {
    id: "particleStore",
    label: "Particle Population",
    type: "store" as const,
    subsystem: "inference" as const,
    ports: {
      inputs: ["resampled_particles"],
      outputs: ["prior_particles"],
    },
  },
  worldState: {
    id: "worldState",
    label: "Canonical World State",
    type: "store" as const,
    subsystem: "belief" as const,
    ports: {
      inputs: ["belief_updates"],
      outputs: ["world_state_query"],
    },
  },
};