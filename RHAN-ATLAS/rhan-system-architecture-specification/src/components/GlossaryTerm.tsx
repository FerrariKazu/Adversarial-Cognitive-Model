import { useState } from "react";
import { findGlossaryEntry } from "../lib/glossary";

export function GlossaryTerm({ term, children }: { term: string; children?: React.ReactNode }) {
  const entry = findGlossaryEntry(term);
  const [open, setOpen] = useState(false);

  if (!entry) return <>{children ?? term}</>;

  return (
    <span
      className="relative inline-block"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="cursor-help border-b border-dotted border-cyan-400/70 font-medium text-inherit hover:text-cyan-300 focus:outline-none"
        aria-label={`${entry.term}: ${entry.short}`}
      >
        {children ?? term}
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-50 mb-2 w-72 max-w-[85vw] -translate-x-1/2 rounded-xl border border-slate-700 bg-slate-900 p-3 text-left text-xs leading-5 text-slate-200 shadow-2xl"
        >
          <span className="block font-semibold text-cyan-300">{entry.term}</span>
          <span className="mt-1 block text-slate-200">{entry.short}</span>
          <span className="mt-1.5 block text-[11px] text-slate-400">{entry.detail}</span>
        </span>
      )}
    </span>
  );
}
