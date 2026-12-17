// BeliefSnapshot conceptual architecture illustration
// Authoritative source: 02_SYSTEM_ARCHITECTURE/CANONICAL_WORLD_STATE.md,
// 06_BELIEF_AND_WORLD_MODEL/BELIEF_STATE.md, 05_PROBABILISTIC_INFERENCE/PARTICLE_MODEL.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface BeliefSnapshotProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Conceptual architecture illustration of the BeliefSnapshot structure.
 *
 * Shows the organization of a belief snapshot as specified in the authoritative
 * documentation. Does NOT represent implementation code or runtime behavior.
 *
 * Critical semantic: `entities` is a projection of the belief state, not a
 * second source of truth. No field is an independent state store. No
 * data-flow relationships are invented where the source specifications
 * do not establish them.
 *
 * This illustration is not normative. Belief snapshot structure is documented
 * in BELIEF_STATE.md and CANONICAL_WORLD_STATE.md. Readers should refer to
 * the source documents for formal definitions and verified behavior.
 */
export function BeliefSnapshot({ sourceRef, caption }: BeliefSnapshotProps) {
  const core: ProcessStep[] = [
    {
      id: "filter",
      title: "filter — ParticleSet",
      body: "The current filtering posterior. This is the authoritative part of the snapshot.",
      status: "b_t^filter",
      tone: "verified",
    },
    {
      id: "smoothed",
      title: "smoothed — LagHistory | null",
      body: "Per-epoch reweighted trajectories over the retained lag. Null when no lag history is held.",
      status: "s_{t-L+1:t}",
      tone: "context",
    },
    {
      id: "boundary",
      title: "boundary — LagBoundaryCheckpoint",
      body: "The normalized forward boundary at tau. It is the forward filtering posterior, never the smoothed marginal.",
      status: "m_{t-L+1}",
      tone: "context",
    },
  ];

  const projections: ProcessStep[] = [
    {
      id: "entities",
      title: "entities — EntitySummary[]",
      body: "Derived from the particles. It is a reporting projection, not a second posterior, and the filter does not use it as a Gaussian proposal.",
      status: "projection",
      tone: "execution",
      aside: (
        <div className="mt-2 overflow-x-auto">
          <MathText
            latex={String.raw`p(\mathrm{exists}) = \sum_{k} w_{k}\,\mathbb{1}\!\left[\xi_{e}^{(k)} = 1\right]`}
            display
          />
        </div>
      ),
    },
    {
      id: "relations",
      title: "scene_relations — SceneRelation[]",
      body: "Physical scene relations: left-of, contains, occludes, interacts. Written Q_{ij,t}.",
      status: "Q_ij,t",
      tone: "model",
    },
    {
      id: "events",
      title: "events — EventHypothesis[]",
      body: "Derived from state and factors. Events are not a second observation store.",
      status: "EventHypothesis",
      tone: "model",
    },
  ];

  const assessment: ProcessStep[] = [
    {
      id: "conflicts",
      title: "conflicts — ConflictRecord[]",
      body: "Retained conflicts. Opposing evidence is retained, never averaged away to produce a confident output.",
      status: "C_t",
      tone: "failure",
    },
    {
      id: "uncertainty",
      title: "uncertainty — UncertaintyRecord",
      body: "State, model, and calibration uncertainty.",
      status: "U_t",
      tone: "context",
    },
    {
      id: "status",
      title: "inference_status",
      body: "state, reason, assignment_tail_bound, ess, budget. INCOMPLETE is a first-class output and may not claim the omitted-mass guarantee.",
      status: "InferenceStatus",
      tone: "context",
    },
  ];

  const provenance: ProcessStep[] = [
    { id: "obs", title: "observation_ids", body: "", tone: "context" },
    { id: "factor", title: "factor_ids", body: "", tone: "context" },
    { id: "checkpoint", title: "checkpoint_id", body: "", tone: "context" },
  ];

  const metadata: ProcessStep[] = [
    { id: "version", title: "belief_version", body: "", tone: "context" },
    { id: "epoch", title: "epoch", body: "", tone: "context" },
    { id: "timestamp", title: "timestamp", body: "start_ns, end_ns", tone: "context" },
  ];

  const not: ProcessStep[] = [
    { id: "n1", title: "Not a set of class probabilities per image" },
    { id: "n2", title: "Not a recurrent hidden vector" },
    { id: "n3", title: "Not the smoothed marginal at the boundary" },
    { id: "n4", title: "Not a world model prediction" },
  ];

  return (
    <IllustrationFigure title="BeliefSnapshot structure" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Core inference state
      </h4>
      <FigureCardGrid items={core} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Derived and relational representations
      </h4>
      <FigureCardGrid items={projections} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Assessment</h4>
      <FigureCardGrid items={assessment} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Provenance</h4>
      <FigureCardGrid items={provenance} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Metadata — version · epoch · timestamp
      </h4>
      <FigureCardGrid items={metadata} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What the belief state is not
      </h4>
      <FigureCardGrid items={not} columns={2} />

      <FigureNote tone="failure">
        Only the belief engine writes the posterior, and only it changes{" "}
        <code>BeliefSnapshot.version</code>; the version increases monotonically. It increments on
        every accepted batch, resample, rejuvenation, or lag advance that changes the particle
        ensemble. A read-only snapshot is immutable and carries the version.
      </FigureNote>
      <FigureNote tone="failure">
        Association, world model, memory, and decision components receive read-only{" "}
        <code>BeliefSnapshot</code> projections. They may cache derived indexes keyed by{" "}
        <code>belief_version</code>; a cache with a stale version is invalid.
      </FigureNote>
      <FigureNote tone="execution">
        <code>scene_relations</code> and <code>evidence dependence</code> are two different relation
        types and must not be merged. A scene relation asserts a physical relationship; evidence
        dependence records same acquisition, same source group, shared latent, or unknown, and
        never asserts a physical relationship.
      </FigureNote>
    </IllustrationFigure>
  );
}
