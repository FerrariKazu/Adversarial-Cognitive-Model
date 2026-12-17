import type { Doc } from "./types";

export interface DocSummary {
  whyItMatters: string;
  readThisIf: string;
}

const CURATED_SUMMARIES: Record<string, DocSummary> = {
  "MASTER_SPECIFICATION.md": {
    whyItMatters:
      "The single consolidated contract for RHAN-ATLAS: what the perception system guarantees, how its 13 subsystems fit together, and what cannot be violated.",
    readThisIf: "You want the authoritative big picture before diving into subsystem details.",
  },
  "IMPLEMENTATION_STATUS.md": {
    whyItMatters:
      "Tracks which implementation waves and acceptance gates (G0–G9) have actually passed versus what is still unverified or blocked.",
    readThisIf: "You need to know what is implemented today versus what remains a specification target.",
  },
  "00_PROJECT_CHARTER/SYSTEM_IDENTITY.md": {
    whyItMatters:
      "Defines what RHAN is—and explicitly what it is not (not a black-box classifier or end-to-end differentiable filter)—and locks the 7 core commitments.",
    readThisIf: "You are new to the project or reconciling RHAN-ATLAS with older terminology.",
  },
  "02_SYSTEM_ARCHITECTURE/EXECUTIVE_ARCHITECTURE.md": {
    whyItMatters:
      "Lays out the 4 architectural layers and the three separations (learned perception vs probabilistic inference, sensing vs computation, evidence vs belief) that keep confidence honest.",
    readThisIf: "You want a crisp architectural mental model of how data flows from pixels to decisions.",
  },
  "05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md": {
    whyItMatters:
      "Specifies the Fixed-Lag Rao-Blackwellized Particle Filter that maintains 512 hypotheses over object identity and existence while updating continuous geometry via UKFs.",
    readThisIf: "You are implementing or auditing the core inference engine (SS7 / PBE).",
  },
  "05_PROBABILISTIC_INFERENCE/UKF_AND_CONTINUOUS_STATE.md": {
    whyItMatters:
      "Explains how each particle tracks continuous 3D/image-plane position and velocity using a numerically stable square-root Unscented Kalman Filter.",
    readThisIf: "You are working on continuous object tracking or state covariance stability.",
  },
  "07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md": {
    whyItMatters:
      "Formalizes when the system should spend budget acquiring a new camera view (VOI) versus re-analyzing existing observations (VOC), without double-counting.",
    readThisIf: "You are building active sensing, compute budgeting, or abstention policies.",
  },
  "14_VALIDATION/ACCEPTANCE_MATRIX.md": {
    whyItMatters:
      "Lists every cumulative acceptance gate (G0–G9), its exact pass/fail criteria, and which wave unlocks each capability.",
    readThisIf: "You are verifying release readiness or checking why a claim level is capped.",
  },
  "18_REFERENCE_EXAMPLES/FIVE_VIEW_INFERENCE_EXAMPLE.md": {
    whyItMatters:
      "Walks through a complete hand-calculated 5-observation example showing shared-source grouping, marginalization, conflict retention, and abstention.",
    readThisIf: "You learn best from concrete numbers and step-by-step arithmetic.",
  },
};

const GROUP_AUDIENCE: Record<string, string> = {
  "Project Charter": "You want the system's core identity, scope boundaries, and authority rules.",
  "Repository Audit": "You are checking how legacy documents and codebase modules map to the current spec.",
  "System Architecture": "You want to understand how subsystems connect across the 4 architectural layers.",
  "Perception": "You are working on visual encoders (SS1 / ENC), ontology, or feature extraction.",
  "Observation & Evidence": "You are handling observation provenance (SS2), likelihood compilation (SS4), or dependence (SS5).",
  "Probabilistic Inference": "You are implementing or reviewing FL-RBPF, particle weights, Murty assignment, or UKFs.",
  "Belief & World Model": "You are working on belief snapshots, state transitions, or predictive world modeling (SS8).",
  "Adaptive Intelligence": "You are designing active sensing (VOI), adaptive compute (VOC), or abstention decisions (SS9–SS11).",
  "Causal Reasoning": "You are reviewing structural causal graphs, interventions, or counterfactuals.",
  "Memory": "You are working on episodic, semantic, or uncertainty/provenance memory (SS12).",
  "Training": "You are training neural encoders, calibrating likelihood heads, or configuring losses.",
  "Software Engineering": "You are implementing runtime contracts, interfaces, or configuration invariants.",
  "Schemas": "You are inspecting canonical JSON Schemas and data-record definitions.",
  "Audit & Reproducibility": "You are verifying hash chains, audit logs (SS13), or deterministic replay.",
  "Validation": "You are checking verification gates (G0–G9), holdout custody, or statistical tests.",
  "Implementation Roadmap": "You are planning or executing dependency-ordered implementation waves.",
  "Architecture Decisions": "You want the rationale and trade-offs behind a specific design decision (ADR).",
  "Research Traceability": "You are tracing architectural choices back to empirical experiments or literature.",
  "Reference Examples": "You want a concrete worked example demonstrating the math or contracts.",
  "Limitations & Deferred": "You are checking known boundaries, deferred capabilities, or open gaps.",
  "Root Documents": "You want top-level orientation, status, or consistency reports across the dossier.",
};

function extractPlainSummary(doc: Doc): string {
  const lines = doc.content.split("\n");
  const paragraphs: string[] = [];
  let buf: string[] = [];
  let inFence = false;

  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("```")) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    if (!line) {
      if (buf.length) {
        paragraphs.push(buf.join(" "));
        buf = [];
      }
      continue;
    }
    if (
      line.startsWith("#") ||
      line.startsWith("|") ||
      line.startsWith("---") ||
      /^\*\*Status:\*\*/i.test(line) ||
      /^\*\*Audience:\*\*/i.test(line) ||
      /^\*\*Owner:\*\*/i.test(line)
    ) {
      continue;
    }
    buf.push(line.replace(/^[-*]\s+/, ""));
  }
  if (buf.length) paragraphs.push(buf.join(" "));

  const candidate = paragraphs.find((p) => p.length > 35) ?? paragraphs[0] ?? "";
  const cleaned = candidate
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();

  if (!cleaned) {
    return `${doc.title} — part of ${doc.group} (${doc.minutes} min read).`;
  }
  return cleaned.length > 260 ? `${cleaned.slice(0, 257).trimEnd()}…` : cleaned;
}

export function getDocSummary(doc: Doc): DocSummary {
  const curated = CURATED_SUMMARIES[doc.file];
  if (curated) return curated;
  return {
    whyItMatters: extractPlainSummary(doc),
    readThisIf: GROUP_AUDIENCE[doc.group] ?? `You are reviewing ${doc.group.toLowerCase()} specifications.`,
  };
}
