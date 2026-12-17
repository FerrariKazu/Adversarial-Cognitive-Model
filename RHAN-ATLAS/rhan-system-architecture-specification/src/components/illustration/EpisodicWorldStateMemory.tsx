// Episodic and World-State Memory illustration
// Sources: 09_MEMORY/EPISODIC_MEMORY.md, 09_MEMORY/WORLD_STATE_MEMORY.md,
// 02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";

export interface EpisodicWorldStateMemoryProps {
  sourceRef?: string;
  caption?: string;
}

export function EpisodicWorldStateMemory({ sourceRef, caption }: EpisodicWorldStateMemoryProps) {
  const stores: ProcessStep[] = [
    {
      id: "episodic",
      title: "Episodic memory — what happened",
      body: "Time-indexed records of observations, belief snapshots, decisions, and their provenance. Append-only: corrections create a new record with a supersedes link rather than editing the old one.",
      status: "stored",
      tone: "input",
    },
    {
      id: "world",
      title: "World-state memory — what is believed now",
      body: "The latest belief snapshot and checkpoints, keyed by entity and belief version. A cache and projection of the authoritative state, not a competing truth.",
      status: "maintained",
      tone: "execution",
    },
  ];

  const contracts: ProcessStep[] = [
    {
      id: "episode",
      title: "EpisodeRecord",
      body: "episode_id, task, start_ns, end_ns, observation_ids[], belief_versions[], decision_ids[], outcome, provenance, retention_class.",
      status: "",
      tone: "context",
    },
    {
      id: "retrieval",
      title: "Episodic retrieval",
      body: "By time, task, entity id, or provenance.",
      status: "",
      tone: "context",
    },
    {
      id: "replay",
      title: "Replay",
      body: "Replaying an episode never creates new observations; it replays factors once.",
      status: "",
      tone: "failure",
    },
    {
      id: "deletion",
      title: "Deletion",
      body: "Governed by retention policy. Deleted evidence cannot re-enter as a new witness.",
      status: "",
      tone: "failure",
    },
  ];

  const worldRules: ProcessStep[] = [
    {
      id: "valid",
      title: "Valid only for its belief_version",
      body: "A world-state record is valid only for the belief version it was derived from.",
      status: "",
      tone: "failure",
    },
    {
      id: "restore",
      title: "Restore is verified, not assumed",
      body: "On restore, verify the checkpoint hash and replay the factors after it.",
      status: "",
      tone: "failure",
    },
    {
      id: "stale",
      title: "Stale records are invalidated, not merged",
      body: "A stale world-state record is discarded rather than folded into a newer one.",
      status: "",
      tone: "failure",
    },
    {
      id: "compact",
      title: "Compaction keeps the audit ledger",
      body: "World-state memory may be compacted, but the audit ledger remains.",
      status: "",
      tone: "context",
    },
  ];

  const distinction: ProcessStep[] = [
    {
      id: "stored",
      title: "Stored (episodic)",
      body: "Append-only records that are never edited. Corrections and retractions leave a supersedes or tombstone trail.",
      status: "",
      tone: "input",
    },
    {
      id: "maintained",
      title: "Maintained (world-state)",
      body: "A live projection keyed by entity id and belief version, rebuilt from belief snapshots rather than written independently.",
      status: "",
      tone: "execution",
    },
  ];

  return (
    <IllustrationFigure title="Episodic records and world-state projection" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">Two stores</h4>
      <FigureCardGrid items={stores} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Episodic memory rules
      </h4>
      <FigureCardGrid items={contracts} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        World-state memory rules
      </h4>
      <FigureCardGrid items={worldRules} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What is stored and what is maintained
      </h4>
      <FigureCardGrid items={distinction} columns={2} />

      <FigureNote tone="failure">
        Episodic memory is the historical record, not a second posterior. World-state memory is a
        projection of the authoritative state, not a competing truth. The belief engine owns the
        only authoritative state, and a belief revision updates the world state without modifying
        the episodic record.
      </FigureNote>
    </IllustrationFigure>
  );
}
