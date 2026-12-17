// Resampling and Metropolis-Hastings — illustrated comparison
// Authoritative source: 05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md,
// 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface ResamplingMHProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration comparing particle states before and after resampling,
 * and demonstrating MH rejuvenation.
 *
 * The resampling method, the rejuvenation trigger, the proposal mixture, and
 * the acceptance rule come from RESAMPLING_AND_REJUVENATION.md.
 *
 * This illustration is not normative. MH behavior and variant distinctions
 * are documented in the authoritative specification. Readers should refer
 * to the source documents for formal definitions and verified behavior.
 * In particular, G5–G9 are NOT RUN; C1-C smoothing is PARTIAL.
 */
export function ResamplingMH({ sourceRef, caption }: ResamplingMHProps) {
  const resampling: ProcessStep[] = [
    {
      id: "when",
      title: "When",
      body: "After the complete epoch evidence batch has been incorporated and the weights have been normalized once.",
      status: "",
      tone: "context",
    },
    {
      id: "trigger",
      title: "Trigger",
      body: "ESS strictly below 0.5 × N_retained — 256 for the initial profile.",
      status: "ESS < 256",
      tone: "failure",
    },
    {
      id: "method",
      title: "Method",
      body: "Systematic resampling with one uniform draw u ~ U(0, 1/N_retained) from the resampling_uniform RNG stream.",
      status: "one draw",
      tone: "model",
    },
    {
      id: "frequency",
      title: "How often",
      body: "At most once per epoch, never between factors and never between assignment candidates.",
      status: "",
      tone: "execution",
    },
    {
      id: "effect",
      title: "Effect",
      body: "Weights become uniform, ancestry ids are preserved, and the particle count stays at 512.",
      status: "",
      tone: "verified",
    },
    {
      id: "audit",
      title: "Audit",
      body: "The pre- and post-resampling ESS, the draw, the RNG stream, and the parent index map are recorded.",
      status: "",
      tone: "context",
    },
  ];

  const rejuvenation: ProcessStep[] = [
    {
      id: "trigger",
      title: "Trigger — both conditions",
      body: "The lag is full (the window spans L epochs) AND the epoch resampled. Otherwise rejuvenation is skipped, with the reason recorded as MH_SKIPPED_NO_RESAMPLE or MH_SKIPPED_LAG_NOT_FULL.",
      status: "",
      tone: "failure",
    },
    {
      id: "mix",
      title: "Proposal mixture",
      body: "Two sweeps per rejuvenation event. Each sweep chooses one move per selected particle: with probability 0.7 a single reassignment of one detection at one lag epoch to a feasible destination; with probability 0.3 a destination swap of two detections in the same exposure.",
      status: "0.7 / 0.3",
      tone: "model",
    },
    {
      id: "proposal",
      title: "Proposal probability",
      body: "q(p → p′) sums over every feasible move that produces the same destination. Using only the probability of the selected move breaks detailed balance when several moves lead to the same state.",
      status: "",
      tone: "model",
    },
    {
      id: "accept",
      title: "Acceptance",
      body: "A rejected move leaves the particle unchanged.",
      status: "",
      tone: "execution",
      aside: (
        <div className="mt-2 overflow-x-auto">
          <MathText
            latex={String.raw`\alpha = \min\!\left(1,\; \frac{\pi(p')\,q(p' \to p)}{\pi(p)\,q(p \to p')}\right)`}
            display
          />
        </div>
      ),
    },
    {
      id: "target",
      title: "What the target is",
      body: "π is the approximate target density of the lag state given the factors already applied, replaying only the affected lag. It is not the full posterior and must not be described as one.",
      status: "",
      tone: "failure",
    },
    {
      id: "guarantees",
      title: "Guarantees and limits",
      body: "Two sweeps are a mixing heuristic, not a convergence guarantee. Acceptance rates below 0.1 or above 0.9 are logged as a mixing warning. MH moves never add evidence and never change the applied-factor ledger.",
      status: "",
      tone: "failure",
    },
  ];

  const ordering: ProcessStep[] = [
    { id: "o1", title: "Normalize weights", body: "", tone: "context" },
    { id: "o2", title: "Compute ESS", body: "", tone: "context" },
    { id: "o3", title: "Optional systematic resample (once)", body: "", tone: "execution" },
    { id: "o4", title: "Optional MH (two sweeps; only if resampled AND lag full)", body: "", tone: "execution" },
    { id: "o5", title: "Optional boundary checkpoint (if lag full)", body: "", tone: "execution" },
    { id: "o6", title: "Lag advance", body: "", tone: "context" },
    { id: "o7", title: "Smoothing over the retained lag", body: "", tone: "context" },
  ];

  return (
    <IllustrationFigure title="Resampling and Metropolis–Hastings rejuvenation" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">Systematic resampling</h4>
      <FigureCardGrid items={resampling} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Metropolis–Hastings rejuvenation
      </h4>
      <FigureCardGrid items={rejuvenation} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Ordering summary
      </h4>
      <ol className="space-y-1.5 text-sm leading-6 text-slate-300">
        {ordering.map((step, index) => (
          <li key={step.id} className="flex gap-3">
            <span className="w-6 shrink-0 text-right text-xs font-semibold text-slate-500">{index + 1}.</span>
            <span>
              {step.title}
              {step.body ? ` — ${step.body}` : ""}
            </span>
          </li>
        ))}
      </ol>

      <FigureNote tone="failure">
        No step may be moved across the boundary checkpoint: the checkpoint must be the forward
        filtering posterior after the epoch's resampling and MH, before old epochs are dropped.
      </FigureNote>
      <FigureNote tone="failure">
        <code>{"unique_discrete_histories / N_retained < 0.05"}</code> sets{" "}
        <code>diversity_status=LOW_DIVERSITY</code>. It does <strong>not</strong> set{" "}
        <code>PARTICLE_DEPLETION</code>; depletion is reserved for effective-sample collapse. Low
        diversity forces abstention or an explicit limitation in any decision that relies on a
        confident posterior.
      </FigureNote>
    </IllustrationFigure>
  );
}
