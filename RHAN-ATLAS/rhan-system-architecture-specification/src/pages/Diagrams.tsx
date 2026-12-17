import { useState } from "react";
import Mermaid from "../components/Mermaid";
import { DOCS } from "../lib/docs";

export default function Diagrams({ go }: { go: (p: string) => void }) {
  const [open, setOpen] = useState<string | null>(null);

  // Filter docs that have diagrams
  const docsWithDiagrams = DOCS.filter((d) => d.diagrams.length > 0);

  return (
    <div className="mx-auto max-w-5xl px-5 pb-24 pt-10 sm:px-8">
      <h1 className="text-3xl font-semibold text-white sm:text-4xl">Diagram gallery</h1>
      <p className="mt-3 max-w-3xl leading-7 text-slate-400">
        Every architecture, inference, perception, evidence, belief, world-model, data-flow and dependency diagram in the blueprint,
        rendered from the same textual architecture notation (Mermaid) that lives in the documents. Open a diagram to render it.
      </p>

      {docsWithDiagrams.length === 0 && (
        <div className="mt-8 rounded-xl border border-slate-800 bg-slate-900/30 p-8 text-center">
          <p className="text-slate-400">No Mermaid diagrams found in the current document set.</p>
          <p className="mt-2 text-sm text-slate-500">Diagrams are extracted from ```mermaid code blocks in markdown files.</p>
        </div>
      )}

      <div className="mt-8 space-y-8">
        {docsWithDiagrams.map((d) => (
          <section key={d.num}>
            <div className="mb-3 flex items-baseline gap-3">
              <span className="font-mono text-xs text-slate-500">{d.num}</span>
              <button onClick={() => go(`/doc/${d.num}`)} className="text-lg font-semibold text-white hover:text-cyan-300">
                {d.title}
              </button>
              <span className="ml-auto text-xs text-slate-500">{d.diagrams.length} diagram{d.diagrams.length !== 1 ? "s" : ""}</span>
            </div>
            <div className="space-y-2">
              {d.diagrams.map((g, i) => {
                const key = `${d.num}-${i}`;
                const isOpen = open === key;
                return (
                  <div key={key} className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/30">
                    <button
                      onClick={() => setOpen(isOpen ? null : key)}
                      className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-sm"
                    >
                      <span className="text-slate-200">{g.title || "Diagram"}</span>
                      <span className="shrink-0 text-xs text-slate-500">{isOpen ? "Hide" : "Render"}</span>
                    </button>
                    {isOpen && (
                      <div className="border-t border-slate-800 px-3 pb-3">
                        <Mermaid code={g.code} />
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}