// Belief Revision & Replay illustration
// Authoritative source: 06_BELIEF_AND_WORLD_MODEL/BELIEF_REVISION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";

export interface BeliefRevisionProps {
  sourceRef?: string;
  caption?: string;
}

export function BeliefRevision({ sourceRef, caption }: BeliefRevisionProps) {
  const triggers: ProcessStep[] = [
    {
      id: "t1",
      title: "A new observation batch",
      body: "A new acquisition.",
      status: "",
      tone: "input",
    },
    {
      id: "t2",
      title: "A computation refinement",
      body: "It produces a new factor from an existing observation. There is no new independent witness.",
      status: "",
      tone: "execution",
    },
    {
      id: "t3",
      title: "A memory re-identification",
      body: "It adds a verified relation.",
      status: "",
      tone: "execution",
    },
    {
      id: "t4",
      title: "A correction record",
      body: "It supersedes a prior observation.",
      status: "",
      tone: "failure",
    },
  ];

  const rules: ProcessStep[] = [
    {
      id: "r1",
      title: "New factors apply exactly once",
      body: "Existing factors are not re-applied. The ledger is checked by factor id and content hash.",
      status: "",
      tone: "failure",
    },
    {
      id: "r2",
      title: "Conflicts are recorded, not resolved by fiat",
      body: "If a new factor contradicts an existing factor, a ConflictRecord is created. The posterior is not forced to a single mode.",
      status: "",
      tone: "failure",
    },
    {
      id: "r3",
      title: "Corrections recompute, they do not subtract",
      body: "When a correction supersedes an observation, the old factor is marked superseded and the new factor is applied. The posterior is recomputed from the last checkpoint plus the affected replay — never by subtracting the old likelihood numerically, which is unstable.",
      status: "",
      tone: "failure",
    },
    {
      id: "r4",
      title: "A revision may lower confidence",
      body: "It must not be suppressed to preserve a prior decision.",
      status: "",
      tone: "execution",
    },
  ];

  const replay: ProcessStep[] = [
    {
      id: "p1",
      title: "Restore the checkpoint",
      body: "Restore the checkpoint at or before the correction epoch τ.",
      status: "step 1",
      tone: "input",
    },
    {
      id: "p2",
      title: "Replay the affected factors",
      body: "Replay factors (τ, t] from the ledger, excluding superseded ids and including replacements.",
      status: "step 2",
      tone: "execution",
    },
    {
      id: "p3",
      title: "Produce a new belief version",
      body: "The old version remains in the audit history.",
      status: "step 3",
      tone: "verified",
    },
  ];

  const prohibited: ProcessStep[] = [
    { id: "x1", title: "Editing a belief snapshot in place" },
    { id: "x2", title: "Deleting the old factor from the audit ledger" },
    { id: "x3", title: "Treating a refinement as an independent observation" },
    { id: "x4", title: "Using future smoothed marginals to revise a past decision retroactively" },
  ];

  return (
    <IllustrationFigure title="Belief revision and truth maintenance" sourceRef={sourceRef} caption={caption}>
      <p className="mb-6 max-w-[74ch] text-sm leading-6 text-slate-400">
        A correction at epoch τ recomputes from the last verified checkpoint. Numeric likelihood
        subtraction is prohibited.
      </p>

      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        1. Four revision triggers
      </h4>
      <FigureCardGrid items={triggers} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        2. Revision rules
      </h4>
      <FigureCardGrid items={rules} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        3. Replay semantics for a correction at τ
      </h4>
      <ProcessFigure steps={replay} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Prohibited</h4>
      <FigureCardGrid items={prohibited} columns={2} />

      <FigureNote tone="failure">
        The applied-factor ledger guarantees each factor group is multiplied at most once per belief
        version (register AI-010).
      </FigureNote>
      <FigureNote tone="execution">
        <strong>Implementation status: specified.</strong> The C1-C process-restart checkpoint
        restore is PASS. The end-to-end revision triggers and the ConflictRecord remain
        specified-only.
      </FigureNote>
    </IllustrationFigure>
  );
}
