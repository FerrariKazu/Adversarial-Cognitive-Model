import { useEffect, useRef, useState } from "react";
import { normalizeMermaidSvg, renderMermaid } from "./mermaidRuntime";

export default function Mermaid({ code }: { code: string }) {
  const [svg, setSvg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    setSvg(null);
    setError(null);
    renderMermaid(code, "base")
      .then((rendered) => { if (!cancelled) setSvg(rendered); })
      .catch((reason: unknown) => { if (!cancelled) setError(reason instanceof Error ? reason.message : String(reason)); });
    return () => { cancelled = true; };
  }, [code]);

  // Draw at the natural extent so the labels keep the size Mermaid gave them.
  useEffect(() => {
    if (svg) normalizeMermaidSvg(containerRef.current);
  }, [svg]);

  if (error) {
    return (
      <div className="my-5 rounded-lg border border-amber-500/40 bg-amber-500/5 p-4" role="alert">
        <div className="mb-2 text-xs font-medium text-amber-300">Diagram could not be rendered. Source notation is shown below.</div>
        <pre className="overflow-x-auto text-xs leading-6 text-slate-300">{error}</pre>
        <pre className="mt-3 overflow-x-auto border-t border-slate-800 pt-3 text-xs leading-6 text-slate-400">{code}</pre>
      </div>
    );
  }

  return (
    <div className="my-6 overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/70 p-4" data-mermaid-code={code}>
      {svg ? (
        <div ref={containerRef} className="mx-auto flex min-w-fit justify-center [&_svg]:h-auto" dangerouslySetInnerHTML={{ __html: svg }} />
      ) : (
        <div className="flex h-20 items-center justify-center gap-2 text-xs text-slate-500">
          <span className="h-2 w-2 animate-pulse rounded-full bg-cyan-400" />
          Rendering diagram…
        </div>
      )}
    </div>
  );
}
