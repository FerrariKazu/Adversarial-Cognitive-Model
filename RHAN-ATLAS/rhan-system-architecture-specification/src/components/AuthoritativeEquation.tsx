import { useEffect, useRef, useState } from "react";
import { DOCS } from "../lib/docs";
import "katex/dist/katex.min.css";
import { TechnicalBlock } from "./TechnicalBlock";

/**
 * Extracts the fenced code block that follows the n-th occurrence of an
 * anchor substring inside an embedded blueprint document. Extraction happens
 * at render time from the deterministic build-embedded document bundle. The
 * docs freshness check detects when that bundle no longer matches its sources.
 */
export function extractFencedBlock(content: string, anchor: string, occurrence = 1): string | null {
  const lines = content.split("\n");
  let seen = 0;
  for (let i = 0; i < lines.length; i++) {
    if (!lines[i].includes(anchor)) continue;
    for (let j = i + 1; j < lines.length; j++) {
      const t = lines[j].trim();
      if (t === "```") {
        const buf: string[] = [];
        let k = j + 1;
        while (k < lines.length && lines[k].trim() !== "```") {
          buf.push(lines[k]);
          k++;
        }
        seen++;
        if (seen === occurrence) return buf.join("\n").trim();
        break;
      }
    }
  }
  return null;
}

export function SourceLink({ file, go, label }: { file: string; go?: (p: string) => void; label?: string }) {
  const exact = DOCS.find((d) => d.file === file);
  const basenameMatches = DOCS.filter((d) => d.file.endsWith(`/${file}`));
  const doc = exact ?? (basenameMatches.length === 1 ? basenameMatches[0] : undefined);
  if (!doc) return <span className="font-mono text-xs text-slate-500">{label ?? file} (not in bundle)</span>;
  const className = "break-all font-mono text-xs text-cyan-300 underline decoration-dotted underline-offset-2 hover:text-cyan-200";
  if (go) return <button onClick={() => go(`/doc/${doc.num}`)} className={className}>{label ?? file}</button>;
  return <a href={`#/doc/${doc.num}`} className={className}>{label ?? file}</a>;
}

interface AuthoritativeEquationProps {
  title: string;
  visualizationId: string;
  file: string;
  anchor: string;
  occurrence?: number;
  go: (p: string) => void;
  /** Optional KaTeX rendering derived from the extracted block. Clearly
   *  labelled as a derived rendering — the extracted block stays authoritative. */
  latex?: string;
  latexLabel?: string;
  latexAnnotations?: { label: string; latex: string }[];
  caption?: string;
  /** Short prose explanation under the block. */
  explanation?: React.ReactNode;
}

function KaTeX({ latex, id, display = true }: { latex: string; id: string; display?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const katex = await import("katex");
        if (mounted && ref.current) {
          katex.default.render(latex, ref.current, { displayMode: display, throwOnError: false, strict: false, output: "html" });
        }
      } catch (err) {
        if (mounted) setError(err instanceof Error ? err.message : "KaTeX render failed");
      }
    })();
    return () => {
      mounted = false;
    };
  }, [latex, display]);
  if (error) return <pre className="text-xs text-rose-300">{error}</pre>;
  return <div ref={ref} data-viz={id} />;
}

export function AuthoritativeEquation({
  title,
  visualizationId,
  file,
  anchor,
  occurrence = 1,
  go,
  latex,
  latexLabel = "Derived KaTeX rendering — the block above is the authoritative form",
  latexAnnotations = [],
  caption,
  explanation,
}: AuthoritativeEquationProps) {
  const doc = DOCS.find((d) => d.file === file);
  const block = doc ? extractFencedBlock(doc.content, anchor, occurrence) : null;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/30 overflow-hidden">
      <div className="border-b border-slate-800 px-4 py-3 flex items-center justify-between gap-3 flex-wrap">
        <h3 className="text-lg font-semibold text-white">{title}</h3>
        <span
          className={`rounded-full px-2 py-0.5 text-[11px] ${
            block ? "border border-emerald-500/50 bg-emerald-500/10 text-emerald-300" : "border border-rose-500/50 bg-rose-500/10 text-rose-300"
          }`}
        >
          {block ? "extracted from embedded source" : "extraction failed"}
        </span>
      </div>
      <div className="px-4 py-4">
        {block ? (
          <TechnicalBlock raw={block} kind="equation" />
        ) : (
          <p className="text-sm text-amber-300">
            Could not extract the block after “{anchor}” from {file}. The build-time bundle may be stale — run{" "}
            <code>npm run docs:index</code>.
          </p>
        )}
        {latex && block && (
          <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
            <p className="mb-2 text-[11px] uppercase tracking-wider text-slate-500">{latexLabel}</p>
            <KaTeX latex={latex} id={visualizationId} />
            {latexAnnotations.length > 0 && (
              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                {latexAnnotations.map((a, i) => (
                  <div key={i} className="text-sm text-slate-400">
                    <span className="text-slate-500">{a.label}: </span>
                    <KaTeX latex={a.latex} id={`${visualizationId}-ann-${i}`} display={false} />
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {explanation && <div className="mt-4 text-sm leading-7 text-slate-300">{explanation}</div>}
      </div>
      <div className="border-t border-slate-800 px-4 py-3 text-xs text-slate-500">
        {caption && <p className="mb-1">{caption}</p>}
        <p>
          Authoritative source: <SourceLink file={file} go={go} />
          {doc?.manifestHash ? (
            <span className="ml-2 font-mono text-[10px] text-slate-600">manifest {doc.manifestHash.slice(0, 12)}…</span>
          ) : null}
        </p>
      </div>
    </div>
  );
}
