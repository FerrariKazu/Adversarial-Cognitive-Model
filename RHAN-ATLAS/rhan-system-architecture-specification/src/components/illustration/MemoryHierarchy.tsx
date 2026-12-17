// Memory Stores and Projection Boundaries illustration
// Sources: 02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md, 09_MEMORY/*,
// 15_IMPLEMENTATION_ROADMAP/WAVE_08_MEMORY.md,
// 14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md (AI-005)
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";

const DEFAULT_SOURCE = [
  "MASTER_SPECIFICATION.md",
  "02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md",
  "09_MEMORY/EPISODIC_MEMORY.md",
  "09_MEMORY/SEMANTIC_MEMORY.md",
  "09_MEMORY/WORLD_STATE_MEMORY.md",
  "09_MEMORY/PROCEDURAL_MEMORY.md",
  "15_IMPLEMENTATION_ROADMAP/WAVE_08_MEMORY.md",
  "14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md",
].join(", ");

const DEFAULT_CAPTION =
  "The belief engine owns the only authoritative state. Every memory store is either history or a projection of it — never a second source of truth.";

const boundaries: ProcessStep[] = [
  {
    id: "authority",
    title: "Authoritative: the belief snapshot",
    body: "The belief engine owns the only authoritative state. A belief snapshot is the machine representation of it.",
    status: "SOURCE OF TRUTH",
    tone: "verified",
  },
  {
    id: "history",
    title: "History: episodic memory",
    body: "Append-only records of what happened. Corrections create a new record with a supersedes link rather than editing the old one.",
    status: "APPEND-ONLY",
    tone: "input",
  },
  {
    id: "projection",
    title: "Projection: world-state memory",
    body: "The latest belief snapshot and checkpoints, keyed by entity and belief version. A cache and projection, not a competing truth.",
    status: "DERIVED VIEW",
    tone: "execution",
  },
  {
    id: "knowledge",
    title: "Versioned knowledge: semantic memory",
    body: "Facts and category knowledge with provenance and confidence. It never overrides an observation factor silently.",
    status: "VERSIONED",
    tone: "model",
  },
  {
    id: "policy",
    title: "Versioned policy: procedural memory",
    body: "Policies and skills with a validated scope and an audited rollback path. It does not store evidence.",
    status: "VERSIONED",
    tone: "model",
  },
  {
    id: "undefined",
    title: "Named but undefined: uncertainty/provenance memory",
    body: "The subsystem registry and the master specification name this fifth class, but no 09_MEMORY document defines its store contract. It is not a documented store and must not be presented as one.",
    status: "AI-005 OPEN",
    tone: "failure",
  },
];

const restore: ProcessStep[] = [
  {
    id: "restore1",
    title: "Restore is verified, not assumed",
    body: "On restore, verify the checkpoint hash and replay the factors after it.",
    status: "",
    tone: "failure",
  },
  {
    id: "restore2",
    title: "A stale record is invalidated, not merged",
    body: "A world-state record is valid only for its belief_version.",
    status: "",
    tone: "failure",
  },
  {
    id: "restore3",
    title: "Replay does not re-count evidence",
    body: "Replaying an episode never creates new observations; it replays factors once. Deleted evidence cannot re-enter as a new witness.",
    status: "",
    tone: "failure",
  },
  {
    id: "restore4",
    title: "Re-identification is a hypothesis",
    body: "Entity ids persist across sessions. A re-identification adds a same_entity hypothesis and a DependenceRecord of type verified_identity only if a certificate exists; otherwise it is a probabilistic association, never a hard merge.",
    status: "",
    tone: "failure",
  },
];

const ledger: ProcessStep[] = [
  {
    id: "l1",
    title: "The audit ledger outlives compaction",
    body: "World-state memory may be compacted, but the audit ledger remains. A superseded factor is never deleted from it.",
    status: "",
    tone: "context",
  },
  {
    id: "l2",
    title: "Memory updates and model updates are different",
    body: "A memory update appends ledger records and changes no neural-network weights. A promoted artifact does not rewrite historical memories.",
    status: "",
    tone: "context",
  },
  {
    id: "l3",
    title: "Memory is a Wave 8 deliverable",
    body: "The stores are specified, not implemented. The wave-8 acceptance criterion is that all five stores round-trip with replay equality and no evidence duplication.",
    status: "WAVE 8",
    tone: "context",
  },
];

export interface MemoryHierarchyProps {
  sourceRef?: string;
  caption?: string;
}

export function MemoryHierarchy({ sourceRef = DEFAULT_SOURCE, caption = DEFAULT_CAPTION }: MemoryHierarchyProps) {
  return (
    <IllustrationFigure title="Memory stores and projection boundaries" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What each store is relative to authority
      </h4>
      <FigureCardGrid items={boundaries} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Rules that keep memory a projection
      </h4>
      <FigureCardGrid items={restore} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The ledger boundary
      </h4>
      <FigureCardGrid items={ledger} columns={3} />

      <FigureNote>
        <strong className="font-semibold text-slate-200">Projection boundary.</strong> The canonical
        belief state remains authoritative; world-state records and entity summaries are derived
        views, not second sources of truth. Episodic memory preserves history. Replay never
        re-counts evidence, and deleted evidence cannot return as a new witness.
      </FigureNote>
    </IllustrationFigure>
  );
}
