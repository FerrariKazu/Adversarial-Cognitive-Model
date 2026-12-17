// Adaptive Computation and Decision Control illustration
// Sources: 07_ADAPTIVE_INTELLIGENCE/ADAPTIVE_COMPUTATION.md,
// 07_ADAPTIVE_INTELLIGENCE/COMPUTATION_CONTROL_LOOP.md,
// 07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md,
// 16_ARCHITECTURE_DECISIONS/ADR_008_SENSING_COMPUTE.md
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface AdaptiveComputationDecisionControlProps {
  sourceRef?: string;
  caption?: string;
}

export function AdaptiveComputationDecisionControl({ sourceRef, caption }: AdaptiveComputationDecisionControlProps) {
  const loop: ProcessStep[] = [
    {
      id: "observe",
      title: "Observe and update the belief",
      body: "The current posterior and its unresolved propositions.",
      status: "",
      tone: "input",
    },
    {
      id: "assess",
      title: "Assess uncertainty and conflict",
      body: "Find what the current belief cannot settle, and how strongly the evidence conflicts.",
      status: "",
      tone: "execution",
    },
    {
      id: "risk",
      title: "Compute decision risk",
      body: "Evaluate the expected loss of the best action under the current belief.",
      status: "",
      tone: "model",
    },
    {
      id: "branch",
      title: "If risk is high, evaluate both budgets",
      body: "Evaluate computation refinements (≤ 3) and sensing requests (≤ 2), then choose the higher validated value.",
      status: "≤ 3 / ≤ 2",
      tone: "execution",
    },
    {
      id: "apply",
      title: "Apply the chosen action",
      body: "A computation action adds or replaces a factor, revises the belief, and re-decides. A sensing action requests and acquires, producing a new observation and a new epoch.",
      status: "",
      tone: "verified",
    },
    {
      id: "decide",
      title: "Otherwise decide or abstain",
      body: "The decision contract applies, including its abstention and escalation outputs.",
      status: "",
      tone: "context",
    },
  ];

  const computation: ProcessStep[] = [
    {
      id: "c1",
      title: "What a computation action does",
      body: "It reprocesses existing observations: a high-resolution crop, more association hypotheses, additional geometric processing, more particles, or model refinement.",
      status: "",
      tone: "model",
    },
    {
      id: "c2",
      title: "It never creates a witness",
      body: "creates_new_observation is always false. A refinement cannot increase the independent witness count.",
      status: "creates_new_observation=false",
      tone: "failure",
    },
    {
      id: "c3",
      title: "Budget",
      body: "At most three optional refinements per observation epoch. Each refinement is audited with its target, cost, and outcome. Budget exhaustion is visible in the decision output as budget.exhausted=true.",
      status: "≤ 3 / epoch",
      tone: "execution",
    },
    {
      id: "c4",
      title: "Anti-double-counting",
      body: "A refined factor replaces the original factor for the same proposition and observation through a supersedes link. It does not add a second independent factor.",
      status: "supersedes",
      tone: "failure",
    },
    {
      id: "c5",
      title: "Value",
      body: "The gain must be estimated from a validated refinement model. A refinement that merely produces a different answer, without a measured loss reduction, has zero expected value.",
      status: "VOC(c)",
      tone: "model",
    },
  ];

  const budgets: ProcessStep[] = [
    {
      id: "b1",
      title: "Sensing budget",
      body: "Allocates sensing actions. A sensing action creates a new ObservationRecord and acquisition id.",
      status: "≤ 2 requests / episode",
      tone: "input",
    },
    {
      id: "b2",
      title: "Computation budget",
      body: "Allocates adaptive operations. A computation action creates a replacement factor with a supersedes link.",
      status: "≤ 3 refinements / epoch",
      tone: "model",
    },
    {
      id: "b3",
      title: "Why they are separate",
      body: "Re-processing an existing image can improve a decision but does not create new evidence. Conflating the two would double-count, so VOI and VOC have separate value functions and separate audits.",
      status: "ADR-008",
      tone: "failure",
    },
  ];

  const stop: ProcessStep[] = [
    { id: "s1", title: "Decision risk below threshold" },
    { id: "s2", title: "Budget exhausted" },
    { id: "s3", title: "No action has positive validated value" },
    { id: "s4", title: "A safety constraint forbids the action" },
    { id: "s5", title: "Inference status is FAILED" },
  ];

  const abstention: ProcessStep[] = [
    { id: "a1", title: "Expected loss of the best action exceeds the task threshold" },
    { id: "a2", title: "Conflict severity exceeds the threshold" },
    { id: "a3", title: "Inference is INCOMPLETE/FAILED beyond the tolerated bound" },
    { id: "a4", title: "Calibration is missing for a probability used in the loss" },
    { id: "a5", title: "A required modality or geometry is UNSUPPORTED" },
    { id: "a6", title: "Safety eligibility fails" },
  ];

  return (
    <IllustrationFigure title="Adaptive computation and decision control" sourceRef={sourceRef} caption={caption}>
      <h4 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The computation control loop
      </h4>
      <ProcessFigure steps={loop} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        What a computation action is
      </h4>
      <FigureCardGrid items={computation} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Sensing and computation budgets — separate
      </h4>
      <FigureCardGrid items={budgets} columns={3} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Stop conditions
      </h4>
      <FigureCardGrid items={stop} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        Abstain when any of these hold
      </h4>
      <FigureCardGrid items={abstention} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The decision rule
      </h4>
      <div className="overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText
          latex={String.raw`d^{*} = \operatorname*{argmin}_{d \in \mathcal{D}} \; \mathbb{E}_{S\sim B}\!\left[L(d, S)\right]`}
          display
        />
      </div>

      <FigureNote tone="failure">
        Posterior probability ≠ calibration ≠ evidence sufficiency ≠ decision risk ≠ action
        eligibility. A high posterior does not automatically authorize an action.
      </FigureNote>
      <FigureNote tone="failure">
        If a refinement fails, the belief is unchanged and the failure is audited. If a sensing
        request cannot be satisfied, the system abstains or escalates; it does not fabricate an
        observation.
      </FigureNote>
      <FigureNote tone="execution">
        Escalation is a decision output, not a failure. It carries the unresolved proposition, the
        evidence summary, and the specific information needed. The decision gate never modifies the
        belief state.
      </FigureNote>
    </IllustrationFigure>
  );
}
