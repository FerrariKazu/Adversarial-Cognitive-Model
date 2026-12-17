// Fixed-Lag Smoothing — temporal illustration
// Authoritative source: 05_PROBABILISTIC_INFERENCE/FIXED_LAG_SMOOTHING.md,
// 05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface FixedLagSmoothingProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Temporal illustration of fixed-lag smoothing.
 *
 * The window definition, the boundary checkpoint, and the smoothing reweight
 * come from FIXED_LAG_SMOOTHING.md and FL_RBPF_SPECIFICATION.md §2.
 *
 * This illustration is not normative. Smoothing behavior and verification
 * status are documented in the authoritative specification. Readers should
 * refer to the source documents for formal definitions and verified behavior.
 */
export function FixedLagSmoothing({ sourceRef, caption }: FixedLagSmoothingProps) {
  const window: ProcessStep[] = [
    {
      id: "length",
      title: "L = 30 epochs",
      body: "The lag is additionally capped at 2.0 s of capture time. It holds d_{t-L+1:t} and per-epoch sufficient statistics.",
      status: "30 epochs",
      tone: "context",
    },
    {
      id: "boundary",
      title: "Boundary checkpoint at tau = t − L + 1",
      body: "The checkpoint is the forward filtering posterior at tau. It is never the smoothed marginal.",
      status: "tau",
      tone: "verified",
    },
    {
      id: "slide",
      title: "The lag advances",
      body: "When the lag is full, epochs older than tau are dropped and the window advances to [tau, t].",
      status: "",
      tone: "execution",
    },
    {
      id: "sliding",
      title: "A sliding window, not a second posterior",
      body: "The lag holds particle trajectories and per-epoch sufficient statistics. Smoothing reweights those trajectories; it does not run a second posterior update.",
      status: "",
      tone: "failure",
    },
  ];

  const reweight: ProcessStep[] = [
    {
      id: "before",
      title: "Factors at or before tau",
      body: "Already incorporated in w_τ. Do not re-apply them.",
      status: "epoch ≤ τ",
      tone: "context",
    },
    {
      id: "after",
      title: "Factors in (tau, t]",
      body: "Only these are used for the smoothing reweight.",
      status: "τ < epoch ≤ t",
      tone: "model",
    },
    {
      id: "ancestry",
      title: "Ancestry is required",
      body: "If a particle's ancestor at tau is not in the stored lag, the trajectory is invalid for that tau and is excluded with a count in the audit.",
      status: "",
      tone: "failure",
    },
    {
      id: "normalize",
      title: "Normalized per tau",
      body: "The smoothed weights are normalized separately for each tau.",
      status: "",
      tone: "execution",
    },
  ];

  const not: ProcessStep[] = [
    { id: "n1", title: "Not a second posterior update" },
    { id: "n2", title: "Not a future-conditioned marginal used as a forward checkpoint" },
    { id: "n3", title: "Does not retroactively change the audit record of the earlier epoch" },
  ];

  return (
    <IllustrationFigure title="Fixed-lag smoothing" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">The window</h4>
      <FigureCardGrid items={window} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The smoothed marginal
      </h4>
      <div className="overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText
          latex={String.raw`p(S_{\tau} \mid O_{1:t}) \approx \sum_{k} w_{t\mid\tau}^{(k)}\, \delta_{S_{\tau}^{(k)}}`}
          display
        />
        <MathText
          latex={String.raw`\log w_{t\mid\tau}^{(k)} = \log w_{\tau}^{(k)} + \sum_{u=\tau+1..t} \log p(O_u \mid S_u^{(k)}, \dots)`}
          display
        />
      </div>

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Which factors are used
      </h4>
      <FigureCardGrid items={reweight} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What smoothing is not
      </h4>
      <FigureCardGrid items={not} columns={1} />

      <FigureNote tone="failure">
        Ancestry-based smoothing degenerates as t − τ grows. The implementation records the number of
        unique ancestors at tau; if that count is below N/10, the smoothed marginal is flagged{" "}
        <code>LOW_DIVERSITY</code> and must not be used for a confident decision.
      </FigureNote>
      <FigureNote tone="failure">
        The smoothing pass consumes no new randomness. Given the same lag history and weights, the
        output is bit-identical.
      </FigureNote>
      <FigureNote tone="execution">
        <strong>Verification status: PARTIAL.</strong> C1-C fixed-lag smoothing is verified only in
        a restricted independent-smoother-supported domain (T=2 discrete smoothed KL median 0.00625,
        p95 0.12075; 16 missing exact entities in 80 epoch comparisons). This is not a claim of
        exact full-history smoothing.
      </FigureNote>
    </IllustrationFigure>
  );
}
