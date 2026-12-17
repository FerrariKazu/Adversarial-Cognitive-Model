// Shared type definitions for RHAN-ATLAS documentation portal

export interface Heading {
  level: number;
  text: string;
  id: string;
}

export interface DiagramRef {
  title: string;
  code: string;
}

export type AuthorityLevel =
  | "L1_SPEC"        // RHAN Full Vision Architecture v0.4 + Amendments
  | "L2_ADR"         // Implementation-level ADRs
  | "L3_RESEARCH"    // Historical research record (Stage 1C, V1-V3.1, M2, CO3D)
  | "L4_IMPL"        // Existing code evidence
  | "L0_ROOT";       // Root-level cross-cutting (CONSISTENCY_REPORT, IMPLEMENTATION_STATUS, etc.)

export type ManifestStatus = "match" | "mismatch" | "unregistered";

export interface Doc {
  num: string;
  file: string;
  title: string;
  group: string;
  content: string;
  headings: Heading[];
  diagrams: DiagramRef[];
  words: number;
  minutes: number;
  category: string;
  authority: AuthorityLevel;
  /** Hash recorded in MANIFEST.sha256, or empty when the page is unregistered. */
  manifestHash: string;
  /** SHA-256 of the exact embedded content. */
  contentHash: string;
  manifestStatus: ManifestStatus;
}

export interface ManifestEntry {
  file: string;
  /** Hash recorded in MANIFEST.sha256. */
  hash: string;
  /** Hash recomputed from the source file at generation time. */
  actualHash: string;
  status: "match" | "mismatch" | "missing";
  docNum?: string;
}

// Evidence levels from ACCEPTANCE_MATRIX.md
export const EVIDENCE_LEVELS = [
  { code: "C0", name: "Specified", description: "Documented in blueprint only; no implementation", color: "slate" },
  { code: "C1", name: "Implemented", description: "Code exists; not tested against requirements", color: "blue" },
  { code: "C2", name: "Unit Tested", description: "Component tests pass in isolation", color: "cyan" },
  { code: "C3", name: "Integration Tested", description: "Cross-component tests pass", color: "sky" },
  { code: "C4", name: "Synthetic Validated", description: "End-to-end on synthetic/generated data", color: "violet" },
  { code: "C5", name: "Real-Data Calibrated", description: "Calibration metrics met on held-out real data", color: "emerald" },
  { code: "C6", name: "Adversarially Audited", description: "Wave 2 structural guarantees verified", color: "teal" },
  { code: "C7", name: "Operational", description: "Deployed with monitoring and rollback", color: "amber" },
  { code: "NR", name: "Not run", description: "Gate not yet executed; no evidence", color: "rose" },
] as const;

export type EvidenceLevel = typeof EVIDENCE_LEVELS[number]["code"];

export const EVIDENCE_COLORS: Record<EvidenceLevel, string> = {
  C0: "bg-slate-500/10 text-slate-400 border-slate-500/30",
  C1: "bg-blue-500/10 text-blue-300 border-blue-500/30",
  C2: "bg-cyan-500/10 text-cyan-300 border-cyan-500/30",
  C3: "bg-sky-500/10 text-sky-300 border-sky-500/30",
  C4: "bg-violet-500/10 text-violet-300 border-violet-500/30",
  C5: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
  C6: "bg-teal-500/10 text-teal-300 border-teal-500/30",
  C7: "bg-amber-500/10 text-amber-300 border-amber-500/30",
  NR: "bg-rose-500/10 text-rose-300 border-rose-500/30",
};

// Helper functions for Markdown component
export function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

export function cleanHeading(text: string): string {
  return text.replace(/[\[\]()]/g, "").trim();
}