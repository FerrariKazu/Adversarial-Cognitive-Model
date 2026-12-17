import type { ReactNode } from "react";
import { RichText } from "./MathText";

export type FigureTone = "input" | "model" | "execution" | "verified" | "failure" | "context";

const toneClasses: Record<FigureTone, string> = {
  input: "border-cyan-500/40 text-cyan-300",
  model: "border-violet-500/40 text-violet-300",
  execution: "border-amber-500/40 text-amber-300",
  verified: "border-emerald-500/40 text-emerald-300",
  failure: "border-rose-500/40 text-rose-300",
  context: "border-slate-700 text-slate-400",
};

export interface ProcessStep {
  id: string;
  title: string;
  body?: string;
  status?: string;
  tone?: FigureTone;
  aside?: ReactNode;
}

export function ProcessFigure({ steps, numbered = true }: { steps: ProcessStep[]; numbered?: boolean }) {
  return (
    <ol className="space-y-0">
      {steps.map((step, index) => {
        const tone = step.tone ?? "context";
        return (
          <li key={step.id} className="relative grid grid-cols-[2rem_minmax(0,1fr)] gap-3 pb-3 last:pb-0">
            {index < steps.length - 1 && <span className="absolute bottom-0 left-4 top-8 w-px bg-slate-700" aria-hidden="true" />}
            <span className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full border bg-slate-950 text-xs font-semibold ${toneClasses[tone]}`}>
              {numbered ? index + 1 : "•"}
            </span>
            <div className={`rounded-md border bg-slate-950/60 p-3.5 ${toneClasses[tone]}`}>
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h4 className="text-sm font-semibold text-slate-100"><RichText text={step.title} /></h4>
                {step.status && <span className="text-[11px] font-medium uppercase tracking-wide">{step.status}</span>}
              </div>
              {step.body && <p className="mt-1.5 text-sm leading-6 text-slate-400"><RichText text={step.body} /></p>}
              {step.aside}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

export function FigureCardGrid({ items, columns = 2 }: { items: ProcessStep[]; columns?: 1 | 2 | 3 }) {
  const grid = columns === 1 ? "sm:grid-cols-1" : columns === 3 ? "sm:grid-cols-2 lg:grid-cols-3" : "sm:grid-cols-2";
  return (
    <div className={`grid gap-3 ${grid}`}>
      {items.map((item) => {
        const tone = item.tone ?? "context";
        return (
          <section key={item.id} className={`rounded-md border bg-slate-950/60 p-4 ${toneClasses[tone]}`}>
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h4 className="text-sm font-semibold text-slate-100"><RichText text={item.title} /></h4>
              {item.status && <span className="text-[11px] font-medium uppercase tracking-wide">{item.status}</span>}
            </div>
            {item.body && <p className="mt-2 text-sm leading-6 text-slate-400"><RichText text={item.body} /></p>}
            {item.aside}
          </section>
        );
      })}
    </div>
  );
}

export function FigureNote({ children, tone = "context" }: { children: ReactNode; tone?: FigureTone }) {
  return <p className={`mt-3 rounded border-l-2 bg-slate-950/50 px-3 py-2 text-sm leading-6 text-slate-400 ${toneClasses[tone]}`}>{children}</p>;
}
