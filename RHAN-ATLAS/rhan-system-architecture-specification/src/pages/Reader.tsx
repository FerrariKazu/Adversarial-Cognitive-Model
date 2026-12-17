import { useEffect, useState } from "react";
import Markdown from "../components/Markdown";
import { DocumentMap } from "../components/DocumentMap";
import { DOCS, type Doc } from "../lib/docs";
import { getDocSummary } from "../lib/docSummaries";

export default function Reader({ doc, go }: { doc: Doc; go: (p: string) => void }) {
  const idx = DOCS.findIndex((d) => d.num === doc.num);
  const prev = DOCS[idx - 1];
  const next = DOCS[idx + 1];
  const [active, setActive] = useState<string>("");

  useEffect(() => {
    window.scrollTo(0, 0);
    setActive("");
  }, [doc.num]);

  useEffect(() => {
    const els = doc.headings
      .map((h) => document.getElementById(h.id))
      .filter((e): e is HTMLElement => !!e);
    if (!els.length) return;
    const onScroll = () => {
      let cur = "";
      for (const el of els) {
        if (el.getBoundingClientRect().top < 140) cur = el.id;
      }
      setActive(cur);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [doc]);

  const tocHeadings = doc.headings.filter((h) => h.level === 2 || h.level === 3);
  const summary = getDocSummary(doc);
  const visualBlocks = (doc.content.match(/```(?:schema|text)?\s*\n[^`]*[┌┐└┘│─]/g) ?? []).length;
  const totalVisuals = doc.diagrams.length + visualBlocks;

  return (
    <div className="mx-auto flex max-w-6xl gap-10 px-5 pb-24 pt-8 sm:px-8">
      <article className="min-w-0 flex-1">
        <div className="mb-6 flex flex-wrap items-center gap-2 rounded-xl border border-slate-800/80 bg-slate-900/40 px-4 py-2.5 text-xs text-slate-400">
          <button onClick={() => go("/")} className="font-medium text-slate-300 hover:text-cyan-300">
            Dossier
          </button>
          <span className="text-slate-600">/</span>
          <span className="text-slate-300">{doc.group}</span>
          <span className="ml-auto flex flex-wrap items-center gap-3">
            <span>{doc.minutes} min read</span>
            {totalVisuals > 0 && (
              <span>{totalVisuals} visual{totalVisuals === 1 ? "" : "s"}</span>
            )}
            <span className="break-all rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-200">{doc.file}</span>
          </span>
        </div>

        <section className="mb-6 rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-4">
          <div className="text-[11px] font-semibold uppercase tracking-widest text-cyan-400">
            Summary / Why This Matters
          </div>
          <p className="mt-1.5 text-sm leading-6 text-slate-200">{summary.whyItMatters}</p>
          <p className="mt-2 text-xs text-slate-400">
            <span className="font-semibold text-slate-200">Read this if: </span>
            {summary.readThisIf}
          </p>
        </section>

        <DocumentMap doc={doc} />

        <Markdown source={doc.content} />

        <nav className="mt-16 grid gap-3 border-t border-slate-800 pt-6 sm:grid-cols-2">
          {prev ? (
            <button
              onClick={() => go(`/doc/${prev.num}`)}
              className="rounded-xl border border-slate-800 p-4 text-left transition hover:border-cyan-500/50"
            >
              <div className="text-xs text-slate-500">← Previous · {prev.num}</div>
              <div className="mt-1 font-medium text-white">{prev.title}</div>
            </button>
          ) : (
            <span />
          )}
          {next ? (
            <button
              onClick={() => go(`/doc/${next.num}`)}
              className="rounded-xl border border-slate-800 p-4 text-right transition hover:border-cyan-500/50"
            >
              <div className="text-xs text-slate-500">Next · {next.num} →</div>
              <div className="mt-1 font-medium text-white">{next.title}</div>
            </button>
          ) : (
            <button
              onClick={() => go("/manifest")}
              className="rounded-xl border border-slate-800 p-4 text-right transition hover:border-cyan-500/50"
            >
              <div className="text-xs text-slate-500">Finally →</div>
              <div className="mt-1 font-medium text-white">MANIFEST.sha256</div>
            </button>
          )}
        </nav>
      </article>

      <aside className="sticky top-24 hidden h-[calc(100vh-7rem)] w-60 shrink-0 overflow-y-auto xl:block">
        <div className="mb-3 text-xs font-semibold uppercase tracking-widest text-slate-500">On this page</div>
        <ul className="space-y-1 border-l border-slate-800">
          {tocHeadings.map((h) => (
            <li key={h.id}>
              <button
                onClick={() => document.getElementById(h.id)?.scrollIntoView({ behavior: "smooth", block: "start" })}
                className={`-ml-px block w-full border-l py-1 text-left leading-5 transition ${
                  h.level === 3 ? "pl-5 text-[12px]" : "pl-3 text-[13px] font-medium"
                } ${
                  active === h.id
                    ? "border-cyan-400 text-cyan-300"
                    : h.level === 3
                      ? "border-transparent text-slate-500 hover:border-slate-600 hover:text-slate-300"
                      : "border-transparent text-slate-400 hover:border-slate-500 hover:text-slate-200"
                }`}
              >
                {h.text}
              </button>
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}
