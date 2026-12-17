import { useState } from "react";
import { GLOSSARY, SUBSYSTEM_CROSSWALK, type GlossaryEntry } from "../lib/glossary";

const CATEGORIES: Array<"All" | GlossaryEntry["category"]> = [
  "All",
  "System",
  "Inference",
  "Evidence",
  "Verification",
  "Crosswalk",
];

export default function Glossary({ go }: { go: (p: string) => void }) {
  const [filter, setFilter] = useState<"All" | GlossaryEntry["category"]>("All");
  const [query, setQuery] = useState("");

  const q = query.trim().toLowerCase();
  const entries = GLOSSARY.filter((e) => {
    if (filter !== "All" && e.category !== filter) return false;
    if (!q) return true;
    return (
      e.term.toLowerCase().includes(q) ||
      e.short.toLowerCase().includes(q) ||
      e.detail.toLowerCase().includes(q) ||
      (e.aliases ?? []).some((a) => a.toLowerCase().includes(q))
    );
  });

  return (
    <div className="mx-auto max-w-5xl px-5 pb-24 pt-10 sm:px-8">
      <div className="mb-8">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">Reference & Naming</p>
        <h1 className="mt-2 text-3xl font-bold text-white sm:text-4xl">Glossary & Subsystem Crosswalk</h1>
        <p className="mt-3 max-w-3xl leading-7 text-slate-300">
          Plain-language definitions for the core terms, gates, and subsystem codes used across RHAN-ATLAS.
          Wherever you see a dotted-underlined term in the portal, hover or tap it for an inline definition.
        </p>
      </div>

      {/* Naming consistency note */}
      <section className="mb-10 rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-5">
        <h2 className="text-base font-semibold text-white">One System, Two Naming Conventions</h2>
        <p className="mt-2 text-sm leading-6 text-slate-300">
          <strong>RHAN</strong> stands for <strong>Reliable Adaptive Visual Perception</strong>. Older sections of the
          dossier occasionally retain the historical expansion <em>&ldquo;Recurrent Hybrid Attention Network&rdquo;</em>;
          both refer to the same architecture. Likewise, the 13 numbered subsystems (<strong>SS1–SS13</strong>) and
          the 3-letter dossier codes (<strong>ENC, OBM, EAE, …</strong>) map 1-to-1 as shown below.
        </p>
      </section>

      {/* Filter + search */}
      <div className="mb-6 flex flex-wrap items-center gap-3">
        <div className="flex flex-wrap gap-1.5">
          {CATEGORIES.map((cat) => (
            <button
              key={cat}
              onClick={() => setFilter(cat)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                filter === cat
                  ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-300"
                  : "border-slate-800 bg-slate-900/40 text-slate-400 hover:text-slate-200"
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter terms…"
          aria-label="Filter glossary terms"
          className="ml-auto w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-sm text-slate-200 placeholder-slate-500 outline-none focus:border-cyan-500/60 sm:w-64"
        />
      </div>

      {/* Terms grid */}
      <div className="grid gap-4 sm:grid-cols-2">
        {entries.map((e) => (
          <div key={e.term} className="rounded-xl border border-slate-800 bg-slate-900/30 p-5">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-base font-semibold text-cyan-300">{e.term}</h3>
              <span className="rounded border border-slate-700 bg-slate-800/70 px-2 py-0.5 text-[11px] text-slate-400">
                {e.category}
              </span>
            </div>
            <p className="mt-2 text-sm font-medium text-white">{e.short}</p>
            <p className="mt-2 text-xs leading-6 text-slate-400">{e.detail}</p>
          </div>
        ))}
      </div>

      {/* Subsystem crosswalk */}
      <section className="mt-12">
        <h2 className="text-xl font-semibold text-white">Subsystem Code Crosswalk (SS1–SS13 ↔ Dossier Codes)</h2>
        <p className="mt-2 text-sm text-slate-400">
          Use this table whenever a document uses 3-letter codes instead of numbered subsystem IDs.
        </p>
        <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-900 text-slate-300">
              <tr>
                <th className="px-4 py-3 font-semibold">SS ID</th>
                <th className="px-4 py-3 font-semibold">Dossier Code</th>
                <th className="px-4 py-3 font-semibold">Subsystem</th>
                <th className="px-4 py-3 font-semibold">Layer</th>
                <th className="px-4 py-3 font-semibold">Plain-language role</th>
              </tr>
            </thead>
            <tbody>
              {SUBSYSTEM_CROSSWALK.map((row) => (
                <tr key={row.ss} className="border-t border-slate-800/60 hover:bg-slate-900/30">
                  <td className="px-4 py-2.5 font-mono text-cyan-300">{row.ss}</td>
                  <td className="px-4 py-2.5 font-mono text-violet-300">{row.code}</td>
                  <td className="px-4 py-2.5 font-medium text-white">{row.name}</td>
                  <td className="px-4 py-2.5 text-slate-400">{row.layer}</td>
                  <td className="px-4 py-2.5 text-slate-300">{row.role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-6 flex flex-wrap gap-3">
          <button
            onClick={() => go("/")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 hover:border-cyan-500 hover:text-cyan-300 transition"
          >
            ← Back to Overview
          </button>
          <button
            onClick={() => go("/architecture-atlas")}
            className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 hover:border-cyan-500 hover:text-cyan-300 transition"
          >
            Open Architecture Atlas →
          </button>
        </div>
      </section>
    </div>
  );
}
