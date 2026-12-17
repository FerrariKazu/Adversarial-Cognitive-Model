// Importance Weights and ESS — particle degeneracy illustration
// Authoritative source: 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md,
// 05_PROBABILISTIC_INFERENCE/RESAMPLING_AND_REJUVENATION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface ImportanceWeightsESSProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration of particle degeneracy and effective sample size.
 *
 * The ESS identity, the resample trigger, and the resampling method come from
 * RESAMPLING_AND_REJUVENATION.md §1 and FL_RBPF_SPECIFICATION.md §1.
 *
 * This illustration is not normative. Weight distributions and degeneracy
 * behavior are documented in the authoritative specification. Readers should
 * refer to the source documents for formal definitions and verified behavior.
 */
export function ImportanceWeightsESS({ sourceRef, caption }: ImportanceWeightsESSProps) {
  const states: ProcessStep[] = [
    {
      id: "balanced",
      title: "Balanced population",
      body: "Weights are spread across the 512 candidates, so the ESS is close to N.",
      status: "ESS ≈ N",
      tone: "verified",
    },
    {
      id: "degenerate",
      title: "Degenerate population",
      body: "Weight concentrates in a small number of candidates. The ESS falls well below N and the population loses its diversity.",
      status: "ESS ≪ N",
      tone: "failure",
    },
    {
      id: "resampled",
      title: "After resampling",
      body: "Systematic resampling makes the weights uniform again. Ancestry ids are preserved and the particle count stays at 512.",
      status: "ESS ≈ N",
      tone: "verified",
    },
  ];

  const rules: ProcessStep[] = [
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
      status: "once per epoch",
      tone: "execution",
    },
    {
      id: "audit",
      title: "Audit",
      body: "The pre- and post-resampling ESS, the draw, the RNG stream, and the parent index map are recorded.",
      status: "recorded",
      tone: "context",
    },
  ];

  return (
    <IllustrationFigure title="Importance weights and effective sample size" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Effective sample size
      </h4>
      <div className="overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText latex={String.raw`\mathrm{ESS} = \frac{1}{\sum_{k} \bigl(w^{(k)}\bigr)^{2}}`} display />
      </div>

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Population states
      </h4>
      <FigureCardGrid items={states} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        When and how the resample happens
      </h4>
      <FigureCardGrid items={rules} columns={2} />

      <FigureNote tone="failure">
        If ESS ≥ 256, no resampling occurs and the 512 candidates are retained unchanged. ESS must
        lie in [1, N] for normalized weights; a value outside that interval is <code>NUMERICAL</code>,
        not a resampling trigger.
      </FigureNote>
      <FigureNote tone="failure">
        ESS ≤ 1 + 1e-9, or all weights −∞, is <code>PARTICLE_DEPLETION</code>. An ESS strictly below
        1 is mathematically impossible for normalized weights and is reported as{" "}
        <code>NUMERICAL</code>, not as depletion.
      </FigureNote>
    </IllustrationFigure>
  );
}
