// Value of Information illustration
// Sources: 07_ADAPTIVE_INTELLIGENCE/* and AI-002 in the architectural inconsistency register.
// Illustrative only — not normative.

import { IllustrationFigure } from "../IllustrationFigure";
import { FigureNote, ProcessFigure } from "../ProcessFigure";
import { RichText } from "../MathText";

const DEFAULT_SOURCE = "07_ADAPTIVE_INTELLIGENCE/VALUE_OF_INFORMATION.md, 07_ADAPTIVE_INTELLIGENCE/ACTIVE_PERCEPTION.md, 07_ADAPTIVE_INTELLIGENCE/DECISION_AND_ABSTENTION.md, 14_VALIDATION/ARCHITECTURAL_INCONSISTENCY_REGISTER.md";

export interface ValueOfInformationProps {
  sourceRef?: string;
  caption?: string;
}

export function ValueOfInformation({ sourceRef = DEFAULT_SOURCE, caption = "Expected loss reduction guides a new acquisition. Compute actions use a separate budget and never create a new witness." }: ValueOfInformationProps) {
  return (
    <IllustrationFigure title="Value of information and expected loss reduction" sourceRef={sourceRef} caption={caption}>
      <ProcessFigure steps={[
        {
          id: "belief",
          title: "Start with the current posterior B",
          body: "Evaluate the decision loss under the current belief. Encoder confidence is not a calibrated posterior, and raw information gain is not decision value.",
          status: "CURRENT STATE",
          tone: "input",
        },
        {
          id: "action",
          title: "Propose a new observation a ∈ A_acq",
          body: "A sensing action creates a new acquisition id. It is distinct from reprocessing existing evidence under the adaptive-computation budget.",
          status: "SENSING ONLY",
          tone: "model",
        },
        {
          id: "outcomes",
          title: "Integrate over outcomes o ∼ p(o | B, a)",
          body: "Each outcome produces B_a+ through the same belief revision machinery. Predictions are not observations.",
          status: "OUTCOME EXPECTATION",
          tone: "context",
        },
        {
          id: "delta-voi",
          title: "ΔVOI(a) = E[L(d*, B)] − E_o[E[L(d*, B_a+)]] ≥ 0",
          body: "The actionable quantity is expected loss reduction: current expected loss minus expected posterior loss. This sign makes useful observations positive.",
          status: "AI-002 DERIVATION",
          tone: "verified",
        },
        {
          id: "decision",
          title: "Request only when benefit exceeds weighted cost and risk",
          body: "Request a iff ΔVOI(a) > λ_c·c(a) + λ_r·r(a), and the VOI interval excludes zero. Otherwise wait, abstain, or escalate under the decision contract.",
          status: "GUARDED DECISION",
          tone: "execution",
        },
      ]} />
      <FigureNote tone="execution">
        <RichText text="AI-002 remains OPEN. This figure uses the register's derived ΔVOI convention; the normative 07 documents still require reconciliation. Do not read it as an approved amendment." />
      </FigureNote>
    </IllustrationFigure>
  );
}
