// Multi-Objective Training Architecture illustration
// Sources: 10_TRAINING/TRAINING_ARCHITECTURE.md and OBJECTIVES_AND_LOSSES.md.
// Illustrative only — not normative.

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, ProcessFigure } from "../ProcessFigure";
import { MathText, RichText } from "../MathText";

const DEFAULT_SOURCE = "10_TRAINING/TRAINING_ARCHITECTURE.md, 10_TRAINING/OBJECTIVES_AND_LOSSES.md";

export interface MultiObjectiveTrainingArchitectureProps {
  sourceRef?: string;
  caption?: string;
}

export function MultiObjectiveTrainingArchitecture({ sourceRef = DEFAULT_SOURCE, caption = "The 16 canonical stages are dependency-ordered. Losses update only their named parameter groups; the filter's discrete operations have no gradients." }: MultiObjectiveTrainingArchitectureProps) {
  return (
    <IllustrationFigure title="Multi-objective training architecture" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={[
        {
          id: "perception",
          title: "Stages 1–3 · Representation, detection, geometry",
          body: "Fit the backbone adapter, detection/segmentation heads, and box/mask variance heads with detection auxiliary and Gaussian NLL objectives.",
          status: "L_det + GEOMETRY NLL",
          tone: "input",
        },
        {
          id: "association",
          title: "Stages 4–7 · Association, scene, dependence, reliability",
          body: "Use structured assignment targets for association, relation labels for scene structure, verified joint outcomes for dependence, and outcome-derived labels for reliability.",
          status: "SEPARATE TARGETS",
          tone: "model",
        },
        {
          id: "factors",
          title: "Stages 8–10 · Factors, belief, world dynamics",
          body: "Train factor likelihoods before small-exact-case belief supervision and world dynamics. Belief loss may update factor and transition models through likelihood, never a learned recurrent filter.",
          status: "FACTORS FIRST",
          tone: "execution",
        },
        {
          id: "policies",
          title: "Stages 11–13 · Decision, sensing, computation",
          body: "Train the decision policy before sensing and computation policies. Sensing and computation remain separate actions with separate losses and budgets.",
          status: "POLICY LAYER",
          tone: "model",
        },
        {
          id: "governance",
          title: "Stages 14–16 · Causal model, calibration, continual learning",
          body: "Causal modeling requires an identified SCM. Calibration is fit on validation only. Continual updates are scoped, versioned, and audited.",
          status: "GATED ARTIFACTS",
          tone: "verified",
        },
      ]} />

      <h4 className="mb-3 mt-6 text-sm font-semibold text-slate-100">Association objective and gradient ownership</h4>
      <FigureCardGrid columns={2} items={[
        {
          id: "global-nll",
          title: "Structured global assignment NLL",
          body: "The target assigns every detection to an entity, a birth slot, or a clutter slot.",
          status: "PRIMARY · L_assoc",
          tone: "model",
          aside: (
            <div className="mt-2 overflow-x-auto">
              <MathText
                latex={String.raw`p_{\theta}(a \mid O, T) = \frac{\exp(s_{\theta}(a))}{\sum_{a' \in A(T)} \exp(s_{\theta}(a'))}`}
                display
              />
              <MathText
                latex={String.raw`L_{\mathrm{assoc}} = -\,\frac{1}{|B|} \sum_{b \in B} \log p_{\theta}(a^{*}_{b} \mid O_{b}, T_{b})`}
                display
              />
            </div>
          ),
        },
        {
          id: "pairwise-aux",
          title: "Pairwise auxiliary regularizer",
          body: "It updates only the association feature trunk and never defines the global posterior, the calibration, or a reported association metric.",
          status: "AUXILIARY ONLY",
          tone: "execution",
          aside: (
            <div className="mt-2 overflow-x-auto">
              <MathText
                latex={String.raw`L_{\mathrm{assoc\_aux}} = \lambda_{\mathrm{pair}} \cdot \mathrm{BCE}(\text{pair\_labels},\; \text{pair\_scores})`}
                display
              />
            </div>
          ),
        },
      ]} />
      <FigureNote>
        <RichText text="The pairwise weight is λ_pair = 0.1 (PROVISIONAL), selected on validation before the test split is opened. Discrete enumeration, assignment sampling, resampling, and MH moves have no gradients. No loss may update a parameter owned by another stage without an explicit interface." />
      </FigureNote>
    </IllustrationFigure>
  );
}
