import { IllustrationFigure } from "../IllustrationFigure";
import { FigureCardGrid, FigureNote, type ProcessStep } from "../ProcessFigure";
import { gateLabel, getGateRows, getStatusSnapshot, type GateState } from "../../lib/status";

const DEFAULT_SOURCE = "14_VALIDATION/ACCEPTANCE_MATRIX.md";

const gateTones: Record<GateState, ProcessStep["tone"]> = {
  pass: "verified",
  fail: "failure",
  notrun: "context",
  unknown: "execution",
};

export interface GateDependencyProps {
  sourceRef?: string;
  caption?: string;
}

export function GateDependency({ sourceRef = DEFAULT_SOURCE, caption }: GateDependencyProps) {
  const snapshot = getStatusSnapshot();
  const gates = getGateRows();
  const g4 = gates.find((gate) => gate.id === "G4");
  const items: ProcessStep[] = gates.map((gate) => ({
    id: gate.id,
    title: gate.id,
    status: gateLabel(gate.state),
    tone: gateTones[gate.state],
    aside: <p className="mt-2 text-sm leading-6 text-slate-400">{gate.requirement}</p>,
  }));
  const defaultCaption = `Acceptance Matrix v${snapshot.acceptanceVersion} (${snapshot.acceptanceDate}). Statuses come from its current G0–G9 rows.`;

  return (
    <IllustrationFigure
      title="Gate status and cumulative acceptance"
      sourceRef={sourceRef}
      caption={caption ?? defaultCaption}
    >
      <FigureCardGrid items={items} columns={3} />
      <FigureNote tone={g4?.state === "fail" ? "failure" : "context"}>
        <strong className="font-semibold text-slate-200">G5 execution is not G5 acceptance.</strong>{" "}
        G5 may execute independently of G4. Under the cumulative rule, a G5 PASS cannot be claimed while G4 FAILs.
        This restricts the claim, not execution of the G5 evaluator.
      </FigureNote>
      <FigureNote>
        <strong className="font-semibold text-slate-200">Cumulative rule.</strong> A later gate cannot be claimed if an
        earlier gate fails. Documentation does not advance any gate.
      </FigureNote>
    </IllustrationFigure>
  );
}
