// Unified Memory Architecture illustration
// Sources: 09_MEMORY/EPISODIC_MEMORY.md, SEMANTIC_MEMORY.md, WORLD_STATE_MEMORY.md,
// PROCEDURAL_MEMORY.md, 02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md;
// AI-005 (fifth memory class) remains OPEN.
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";

export interface UnifiedMemoryArchitectureProps {
  sourceRef?: string;
  caption?: string;
}

export function UnifiedMemoryArchitecture({ sourceRef, caption }: UnifiedMemoryArchitectureProps) {
  const stores: ProcessStep[] = [
    {
      id: "episodic",
      title: "Episodic memory",
      body: "Time-indexed records of what happened: observations, belief snapshots, decisions, and their provenance. The historical record, not a second posterior.",
      status: "09_MEMORY/EPISODIC_MEMORY.md",
      tone: "input",
    },
    {
      id: "semantic",
      title: "Semantic memory",
      body: "Versioned facts and category knowledge with provenance and confidence: object categories, color families, scene-relation vocabulary, task definitions.",
      status: "09_MEMORY/SEMANTIC_MEMORY.md",
      tone: "model",
    },
    {
      id: "world",
      title: "World-state memory",
      body: "The latest belief snapshot and checkpoints, keyed by entity and belief version. A cache and projection of the authoritative state, not a competing truth.",
      status: "09_MEMORY/WORLD_STATE_MEMORY.md",
      tone: "execution",
    },
    {
      id: "procedural",
      title: "Procedural memory",
      body: "Versioned policies and skills: decision thresholds, active-sensing policies, computation policies, calibration maps, tool configurations.",
      status: "09_MEMORY/PROCEDURAL_MEMORY.md",
      tone: "verified",
    },
  ];

  const rules: ProcessStep[] = [
    {
      id: "e1",
      title: "Episodic — append-only",
      body: "Corrections create a new record with a supersedes link. Replaying an episode never creates new observations; it replays factors once. Deleted evidence cannot re-enter as a new witness.",
      status: "",
      tone: "failure",
    },
    {
      id: "s1",
      title: "Semantic — every fact has provenance",
      body: "Unsourced facts are PROVISIONAL. Conflicting facts are retained with a conflict id, and resolution requires evidence. Semantic memory never overrides an observation factor silently, and expiration is explicit.",
      status: "",
      tone: "failure",
    },
    {
      id: "w1",
      title: "World-state — valid for one belief version",
      body: "A world-state record is valid only for its belief_version. On restore, verify the checkpoint hash and replay the factors after it. A stale record is invalidated, never merged.",
      status: "",
      tone: "failure",
    },
    {
      id: "p1",
      title: "Procedural — used only within its validated scope",
      body: "Performance is reported with n and split. A new version requires a regression check; a failed check keeps the old version. Rollback is explicit and audited. Procedural memory does not store evidence.",
      status: "",
      tone: "failure",
    },
  ];

  const distinctions: ProcessStep[] = [
    {
      id: "d1",
      title: "Episodic is the record; world-state is the projection",
      body: "Episodic records are immutable and append-only. World-state is a live projection derived from belief snapshots, and it is never independently written.",
      status: "",
      tone: "failure",
    },
    {
      id: "d2",
      title: "Semantic knowledge is not episodic memory",
      body: "Generalized knowledge and a specific stored episode are different things with different contracts.",
      status: "",
      tone: "context",
    },
    {
      id: "d3",
      title: "Procedures are not experiences",
      body: "A versioned policy and an immutable episode record are different objects, with different registries and safeguards.",
      status: "",
      tone: "context",
    },
    {
      id: "d4",
      title: "Re-identification is a hypothesis",
      body: "Entity ids persist across sessions, but a re-identification adds a same_entity hypothesis and a DependenceRecord of type verified_identity only if a certificate exists. Otherwise it is a probabilistic association, never a hard merge.",
      status: "",
      tone: "failure",
    },
  ];

  return (
    <IllustrationFigure title="Memory architecture" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Four documented stores
      </h4>
      <FigureCardGrid items={stores} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What each store guarantees
      </h4>
      <FigureCardGrid items={rules} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Key distinctions
      </h4>
      <FigureCardGrid items={distinctions} columns={2} />

      <FigureNote tone="failure">
        <strong>AI-005 remains OPEN.</strong> The subsystem registry lists five memory classes —
        episodic, semantic, world-state, procedural, and uncertainty/provenance — but the fifth has no
        document. The <code>09_MEMORY/</code> directory holds four stores plus{" "}
        <code>CONTINUAL_LEARNING.md</code>, which is a process rather than a store. This figure shows
        the four documented stores and does not invent a fifth.
      </FigureNote>
    </IllustrationFigure>
  );
}
