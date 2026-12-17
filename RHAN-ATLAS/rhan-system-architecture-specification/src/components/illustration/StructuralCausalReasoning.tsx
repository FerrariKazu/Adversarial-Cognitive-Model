// Structural Causal Reasoning & Identification Ladder illustration
// Authoritative source: 08_CAUSAL_REASONING/INTERVENTION_MODEL.md,
// 08_CAUSAL_REASONING/CAUSAL_VALIDATION.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface StructuralCausalReasoningProps {
  sourceRef?: string;
  caption?: string;
}

/**
 * Illustration of the causal query path and the normative claim-evidence
 * ladder.
 *
 * Predictive validation never implies causal identification. Every claim tier
 * demands its own empirical warrant, and the tiers are not interchangeable.
 */
export function StructuralCausalReasoning({ sourceRef, caption }: StructuralCausalReasoningProps) {
  const query: ProcessStep[] = [
    {
      id: "q1",
      title: "Locate the SCM and verify supported_scope",
      body: "A registered structural causal model must cover the query before anything else happens.",
      status: "",
      tone: "context",
    },
    {
      id: "q2",
      title: "Apply the intervention",
      body: "Replace the structural equation for X with x — graph surgery, not a conditioning operation.",
      status: "do(X = x)",
      tone: "execution",
    },
    {
      id: "q3",
      title: "Propagate through the remaining equations",
      body: "Compute the truncated factorization over the remaining equations.",
      status: "",
      tone: "execution",
    },
    {
      id: "q4",
      title: "Condition on the available evidence",
      body: "Condition on E through the belief and evidence interface.",
      status: "",
      tone: "model",
    },
    {
      id: "q5",
      title: "Return the distribution and the status",
      body: "The answer carries its identification status and is valid only under the SCM's identification assumptions.",
      status: "identification_status",
      tone: "verified",
    },
  ];

  const statuses: ProcessStep[] = [
    {
      id: "identified",
      title: "IDENTIFIED",
      body: "The effect is point-identified under the model's assumptions.",
      status: "",
      tone: "verified",
    },
    {
      id: "partial",
      title: "PARTIALLY_IDENTIFIED",
      body: "Only bounds are identified. Reporting a point effect when only bounds are identified is prohibited.",
      status: "bounds",
      tone: "execution",
    },
    {
      id: "not",
      title: "NOT_IDENTIFIED",
      body: "In scope, but no identifying variation. An out-of-scope query must return NOT_IDENTIFIED.",
      status: "",
      tone: "failure",
    },
    {
      id: "oos",
      title: "OUT_OF_SCOPE",
      body: "No registered SCM covers the query.",
      status: "",
      tone: "context",
    },
  ];

  const ladder: ProcessStep[] = [
    {
      id: "t1",
      title: "Tier 1 · Association",
      body: "Held-out predictive likelihood. This does not warrant a do-claim.",
      status: "predictive_validated",
      tone: "context",
    },
    {
      id: "t2",
      title: "Tier 2 · Intervention effect",
      body: "A randomized or controlled intervention, or a justified natural experiment.",
      status: "do(X = x) warranted",
      tone: "verified",
    },
    {
      id: "t3",
      title: "Tier 3 · Counterfactual",
      body: "An identified SCM, a validated abduction, and a sensitivity analysis.",
      status: "unit-level Y_x",
      tone: "execution",
    },
    {
      id: "t4",
      title: "Tier 4 · Mechanism",
      body: "A targeted ablation or intervention that separates competing mechanisms.",
      status: "mechanism_identified",
      tone: "model",
    },
  ];

  const tests: ProcessStep[] = [
    { id: "x1", title: "Graph consistency", body: "Implied conditional independences versus data." },
    { id: "x2", title: "Intervention recovery", body: "Simulate a known SCM, apply do, compare." },
    { id: "x3", title: "Placebo intervention", body: "An irrelevant intervention must show no effect. Hiding a failed placebo test is prohibited." },
    { id: "x4", title: "Sensitivity", body: "Unmeasured confounding band. Report if the sign flips." },
    { id: "x5", title: "Scope", body: "An out-of-scope query must return NOT_IDENTIFIED." },
  ];

  const separation: ProcessStep[] = [
    {
      id: "camera",
      title: "do(camera_move)",
      body: "Changes what can be observed. It does not change the physical object.",
      status: "",
      tone: "context",
    },
    {
      id: "object",
      title: "do(object_move)",
      body: "Changes the world.",
      status: "",
      tone: "execution",
    },
    {
      id: "predictive",
      title: "p(Y | X)",
      body: "A predictive model is not an intervention model and may not be used as one.",
      status: "",
      tone: "failure",
    },
  ];

  return (
    <IllustrationFigure title="Structural causal reasoning" sourceRef={sourceRef} caption={caption}>
      <p className="mb-6 max-w-[74ch] text-sm leading-6 text-slate-400">
        Predictive validation never implies causal identification; every claim tier demands its own
        empirical warrant.
      </p>

      <div className="mb-4 overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText latex={String.raw`p(Y \mid \mathrm{do}(X=x),\, E)`} display />
      </div>

      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        1. Intervention query and identification gate
      </h4>
      <ProcessFigure steps={query} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Identification status
      </h4>
      <FigureCardGrid items={statuses} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        2. Normative claim-evidence ladder
      </h4>
      <ProcessFigure steps={ladder} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Required tests
      </h4>
      <FigureCardGrid items={tests} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Separation of intervention kinds
      </h4>
      <FigureCardGrid items={separation} columns={3} />

      <FigureNote tone="failure">
        A causal claim requires an intervention experiment or a clearly justified natural
        experiment. Predictive accuracy alone never validates an intervention effect, and an LLM's
        narrative is never causal evidence.
      </FigureNote>
      <FigureNote tone="execution">
        <strong>Gate G9 status: deferred.</strong> The causal subsystem is deferred (G9 NOT RUN).
        The provenance flags <code>predictive_validated</code> and{" "}
        <code>mechanism_identified</code> are stored independently. Register AI-004.
      </FigureNote>
    </IllustrationFigure>
  );
}
