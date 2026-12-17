// Observation to Belief — conceptual flow illustration
// Authoritative source: 00_PROJECT_CHARTER/SYSTEM_IDENTITY.md,
// 02_SYSTEM_ARCHITECTURE/INFORMATION_FLOW.md, 02_SYSTEM_ARCHITECTURE/SUBSYSTEM_REGISTRY.md,
// 02_SYSTEM_ARCHITECTURE/SYSTEM_CONTRACT.md, 04_OBSERVATION_AND_EVIDENCE/*, 05_PROBABILISTIC_INFERENCE/*
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";

export interface ObservationToBeliefProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Overview illustration: RHAN — From observation to belief.
 *
 * The figure makes the four things that are often conflated visible:
 *   Observation → Evidence → Belief → World State.
 *
 * The step order is the per-epoch order from INFORMATION_FLOW.md, with the
 * owning subsystem from SUBSYSTEM_REGISTRY.md. The figure also records the
 * routes that are forbidden, because those are what make the distinctions
 * above real rather than decorative.
 *
 * This illustration is not normative. Readers should refer to the source
 * documents for formal definitions and verified behavior.
 */
export function ObservationToBelief({ sourceRef, caption }: ObservationToBeliefProps) {
  const distinctions: ProcessStep[] = [
    {
      id: "observation",
      title: "Observation",
      body: "A validated, hashed, canonicalized record of what arrived from a sensor. It states what was seen and when — not what it means.",
      status: "SS2",
      tone: "input",
    },
    {
      id: "evidence",
      title: "Evidence",
      body: "A proposition-scoped likelihood compiled from typed measurements, carrying calibration, reliability, dependence and provenance. A factor is not a weight and not a universal scalar support value.",
      status: "SS4 / SS5 / SS6",
      tone: "model",
    },
    {
      id: "belief",
      title: "Belief",
      body: "The authoritative posterior over entities and their states, maintained by the FL-RBPF. Only SS7 writes it; only SS7 changes BeliefSnapshot.version.",
      status: "SS7",
      tone: "verified",
    },
    {
      id: "world",
      title: "World State",
      body: "The canonical, versioned, entity-centric projection of the belief — entities, tracks, identity, and the relations between them. It is read from the belief, not written beside it.",
      status: "SS8 / canonical world state",
      tone: "execution",
    },
  ];

  const epoch: ProcessStep[] = [
    {
      id: "validate",
      title: "Validate and canonicalize the observation",
      body: "SS2 hashes the payload and the decoded content, then runs the exact-retransmission test against acquisition_id.",
      status: "SS2",
      tone: "input",
    },
    {
      id: "encode",
      title: "Encode into typed measurements",
      body: "SS1 produces detections, masks, object tokens, the scene token and typed heads.",
      status: "SS1",
      tone: "execution",
    },
    {
      id: "associate",
      title: "Propose associations",
      body: "SS3 emits an assignment matrix plus births and clutter. A proposal set is not a posterior.",
      status: "SS3",
      tone: "execution",
    },
    {
      id: "compile",
      title: "Compile evidence factors",
      body: "SS4 compiles one factor φ_g per proposition.",
      status: "SS4",
      tone: "model",
    },
    {
      id: "dependence",
      title: "Group by dependence",
      body: "SS5 records R_g, joint groups and unknown-dependence flags.",
      status: "SS5",
      tone: "model",
    },
    {
      id: "reliability",
      title: "Attach reliability and uncertainty",
      body: "SS6 attaches calibrated reliability and measurement and model uncertainty.",
      status: "SS6",
      tone: "model",
    },
    {
      id: "update",
      title: "Update the posterior",
      body: "SS7 enumerates, weights, normalizes and resamples once. It is the sole writer of the authoritative posterior.",
      status: "SS7",
      tone: "verified",
    },
    {
      id: "conflict",
      title: "Record conflict and uncertainty",
      body: "SS7 and SS6 emit conflict records and uncertainty records. Opposing evidence is retained, not averaged away.",
      status: "SS7 / SS6",
      tone: "failure",
    },
    {
      id: "predict",
      title: "Predict",
      body: "SS8 produces world predictions from the belief.",
      status: "SS8",
      tone: "execution",
    },
    {
      id: "decide",
      title: "Decide or request",
      body: "SS11 weighs decision risk against the value of information (SS9 / SS10). A computation action re-processes existing observations and never creates independent evidence; only a sensing action creates a genuinely new observation.",
      status: "SS11",
      tone: "verified",
    },
    {
      id: "record",
      title: "Write memory and audit",
      body: "SS12 stores memory and SS13 appends the audit entry.",
      status: "SS12 / SS13",
      tone: "context",
    },
  ];

  const forbidden: ProcessStep[] = [
    { id: "f1", title: "Filename-derived frame numbers into identity" },
    { id: "f2", title: "Attention weights into evidence weights" },
    { id: "f3", title: "Similarity scores into suppression decisions" },
    { id: "f4", title: "Encoder confidence into reliability without calibration" },
    { id: "f5", title: "A predicted state into an observation record" },
    { id: "f6", title: "A smoothed marginal into a forward boundary checkpoint" },
    { id: "f7", title: "A repeated factor ID into a second posterior multiplication" },
  ];

  return (
    <IllustrationFigure title="From observation to belief" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">Four distinct objects</h4>
      <FigureCardGrid items={distinctions} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Per observation epoch
      </h4>
      <ProcessFigure steps={epoch} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Routes that must never flow
      </h4>
      <FigureCardGrid items={forbidden} columns={2} />

      <FigureNote tone="failure">
        Encoder confidence is not a posterior, and only SS7 writes the posterior. SS3 proposes and SS4
        compiles; neither one may multiply a posterior.
      </FigureNote>
    </IllustrationFigure>
  );
}
