import { looksLikeMath } from "../lib/math";
import { Notation, RichText } from "./MathText";

export type TechnicalBlockKind = "equation" | "schema" | "ascii" | "code";

function FormulaLine({ line }: { line: string }) {
  const indent = line.match(/^\s*/)?.[0].length ?? 0;
  const trimmed = line.trim();
  if (!trimmed) return <div className="h-4" />;
  const commentAt = trimmed.indexOf(" #");
  const expression = commentAt >= 0 ? trimmed.slice(0, commentAt).trim() : trimmed;
  const comment = commentAt >= 0 ? trimmed.slice(commentAt).trim() : "";
  return (
    <div className="grid gap-1 py-1.5 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-baseline" style={{ paddingLeft: `${Math.min(indent, 12) * 0.45}rem` }}>
      <div className="min-w-0 overflow-x-auto py-0.5">
        {looksLikeMath(expression) ? <Notation>{expression}</Notation> : <RichText text={expression} className="text-slate-300" />}
      </div>
      {comment && <span className="text-xs leading-5 text-slate-500">{comment}</span>}
    </div>
  );
}

function SchemaLine({ line }: { line: string }) {
  const indent = line.match(/^\s*/)?.[0].length ?? 0;
  const trimmed = line.trim();
  if (!trimmed) return <div className="h-3" />;
  // A schema field is `name: type`. It is a contract literal, never a
  // formula, so it is matched before the math check.
  const field = /^([\w.-]+)(\s*:\s*)(.*)$/.exec(trimmed);
  if (field) {
    return (
      <div className="border-l border-slate-800 py-1 pl-3 font-mono text-[12.5px] leading-6" style={{ marginLeft: `${Math.min(indent, 12) * 0.35}rem` }}>
        <span className="text-cyan-300">{field[1]}</span>
        <span className="text-slate-600">{field[2]}</span>
        <RichText text={field[3]} className="text-slate-300" />
      </div>
    );
  }
  if (looksLikeMath(trimmed)) return <FormulaLine line={line} />;
  return (
    <div className="border-l border-slate-800 py-1 pl-3 font-mono text-[12.5px] leading-6" style={{ marginLeft: `${Math.min(indent, 12) * 0.35}rem` }}>
      <RichText text={trimmed} className="text-slate-300" />
    </div>
  );
}

export function TechnicalBlock({ raw, kind = "code", title }: { raw: string; kind?: TechnicalBlockKind; title?: string }) {
  const headings = {
    equation: ["Mathematical specification", "KaTeX rendering · source notation preserved below"],
    schema: ["Schema / contract", "Structured fields and inline mathematics"],
    ascii: ["Architecture schematic", "Source notation · scroll horizontally when needed"],
    code: ["Source notation", "Contract text"],
  } as const;
  const [defaultTitle, subtitle] = headings[kind];

  return (
    <figure className="my-6 overflow-hidden rounded-lg border border-slate-800 bg-slate-950/80">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-800 bg-slate-900/60 px-4 py-2.5">
        <span className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-200">{title ?? defaultTitle}</span>
        <span className="text-[11px] text-slate-500">{subtitle}</span>
      </figcaption>
      {kind === "ascii" ? (
        <pre className="overflow-x-auto whitespace-pre p-4 font-mono text-[12.5px] leading-[1.4] text-slate-200 [font-variant-ligatures:none] [overflow-wrap:normal]">{raw.replace(/\n$/, "")}</pre>
      ) : (
        <div className="px-4 py-3 text-[14px] leading-7">
          {raw.replace(/\n$/, "").split("\n").map((line, index) => kind === "equation" ? <FormulaLine key={index} line={line} /> : <SchemaLine key={index} line={line} />)}
        </div>
      )}
      {kind === "equation" && (
        <details className="border-t border-slate-800 px-4 py-2.5 text-xs text-slate-500">
          <summary className="cursor-pointer select-none text-slate-400 hover:text-cyan-300">View exact source notation</summary>
          <pre className="mt-3 overflow-x-auto rounded border border-slate-800 bg-slate-950 p-3 font-mono text-[12px] leading-6 text-slate-300">{raw}</pre>
        </details>
      )}
    </figure>
  );
}
