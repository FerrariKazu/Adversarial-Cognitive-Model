// Active Perception Loop illustration
// Sources: 07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md, VALUE_OF_INFORMATION.md,
// 07_ADAPTIVE_INTELLIGENCE/COMPUTATION_CONTROL_LOOP.md; AI-002 remains open.
// License: illustrative only — not normative

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure, type ProcessStep } from "../ProcessFigure";
import { MathText } from "../MathText";

export interface ActivePerceptionLoopProps {
  sourceRef?: string;
  caption?: string;
}

export function ActivePerceptionLoop({ sourceRef, caption }: ActivePerceptionLoopProps) {
  const loop: ProcessStep[] = [
    {
      id: "belief",
      title: "Current belief state",
      body: "The current posterior and its unresolved propositions. The belief engine owns the only authoritative state.",
      status: "B",
      tone: "input",
    },
    {
      id: "uncertainty",
      title: "Uncertainty and unresolved information",
      body: "Assess uncertainty and conflict to find which propositions the current belief cannot settle.",
      status: "",
      tone: "execution",
    },
    {
      id: "candidates",
      title: "Candidate observation or sensing action",
      body: "A sensing action creates a genuinely new observation: request an image, move the camera, change exposure, observe longer, select another sensor, or request a modality.",
      status: "SensingAction",
      tone: "model",
    },
    {
      id: "evaluate",
      title: "Evaluation and action selection",
      body: "Estimate the value of each candidate by sampling outcomes from the world model, updating a shadow belief for each sample, and computing the decision loss. Report the mean and an interval.",
      status: "ΔVOI",
      tone: "model",
    },
    {
      id: "acquire",
      title: "Acquisition of the new observation",
      body: "The selected action is executed and an observation record with a new acquisition id is added. This is the only step in the loop that creates new evidence.",
      status: "",
      tone: "verified",
    },
    {
      id: "evidence",
      title: "Evidence construction",
      body: "The new observation is validated, hashed, encoded, and compiled into proposition-scoped evidence factors.",
      status: "",
      tone: "execution",
    },
    {
      id: "revision",
      title: "Belief revision",
      body: "The factors are applied to the belief, producing a new belief version and a new inference status.",
      status: "",
      tone: "verified",
    },
    {
      id: "complete",
      title: "Perception cycle complete",
      body: "The decision is taken under the decision contract, or the loop asks again when the remaining risk justifies it.",
      status: "",
      tone: "context",
    },
  ];

  const policy: ProcessStep[] = [
    {
      id: "p1",
      title: "Ask only when the value exceeds the weighted cost",
      body: "Request a ⇔ ΔVOI(a) > λ_c·c(a) + λ_r·r(a), and only when the VOI interval excludes zero.",
      status: "",
      tone: "failure",
    },
    {
      id: "p2",
      title: "At most two consecutive active requests per task episode",
      body: "ADR-008 sets the limit at ≤2 requests per episode.",
      status: "≤ 2 / episode",
      tone: "execution",
    },
    {
      id: "p3",
      title: "A request must name the proposition it resolves",
      body: "The unresolved proposition is part of the request, not an afterthought.",
      status: "",
      tone: "context",
    },
    {
      id: "p4",
      title: "A refused or unavailable request is recorded",
      body: "It is not silently retried forever. If a sensing request cannot be satisfied, the system abstains or escalates; it does not fabricate an observation.",
      status: "",
      tone: "failure",
    },
  ];

  const guards: ProcessStep[] = [
    {
      id: "g1",
      title: "LOWER_BOUND_ONLY",
      body: "VOI computed under INCOMPLETE inference is marked as a lower bound only.",
      status: "",
      tone: "failure",
    },
    {
      id: "g2",
      title: "PROVISIONAL",
      body: "VOI from an uncalibrated outcome model is PROVISIONAL and cannot justify an autonomous action.",
      status: "",
      tone: "failure",
    },
    {
      id: "g3",
      title: "UNCERTAIN",
      body: "If the interval crosses zero, the action is UNCERTAIN.",
      status: "",
      tone: "execution",
    },
    {
      id: "g4",
      title: "Safety is not overridable",
      body: "VOI never overrides a safety constraint.",
      status: "",
      tone: "verified",
    },
  ];

  return (
    <IllustrationFigure title="Active perception loop" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={loop} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Policy</h4>
      <FigureCardGrid items={policy} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">Guards</h4>
      <FigureCardGrid items={guards} columns={2} />

      <h4 className="mb-2 mt-8 text-sm font-semibold uppercase tracking-wide text-slate-400">
        The value of a sensing action
      </h4>
      <div className="overflow-x-auto rounded-md border border-slate-800 bg-slate-950/60 p-4">
        <MathText
          latex={String.raw`\Delta\mathrm{VOI}(a) = \mathbb{E}_{S\sim B}\!\left[L(d^{*}(B), S)\right] - \mathbb{E}_{o}\!\left[\mathbb{E}_{S\sim B_{a}^{+}}\!\left[L(d^{*}(B_{a}^{+}), S)\right]\right] \;\ge\; 0`}
          display
        />
      </div>

      <FigureNote tone="failure">
        A sensing action adds an observation record and an acquisition id. A computation action does
        not. This distinction is enforced in the audit schema.
      </FigureNote>
      <FigureNote tone="execution">
        <strong>AI-002 remains OPEN.</strong> This figure uses the register's derived{" "}
        <code>ΔVOI</code> convention — current expected loss minus expected posterior loss. The
        normative 07 documents still disagree on sign, order, and cost weighting, and their
        &ldquo;ask iff VOI &gt; 0&rdquo; rule is not executable as written. Do not read this figure as
        an approved amendment.
      </FigureNote>
    </IllustrationFigure>
  );
}
