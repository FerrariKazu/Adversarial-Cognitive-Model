import { useEffect, useRef, useState } from "react";
import { IllustrationFigure } from "../IllustrationFigure";
import { normalizeMermaidSvg, renderMermaid } from "../mermaidRuntime";

export interface ArchitectureDiagramProps {
  title: string;
  diagramId: string;
  mermaidCode: string;
  caption?: string;
  sourceRef?: string;
  clickableNodes?: Record<string, string>;
  theme?: "dark" | "base";
}

export function ArchitectureDiagram({
  title,
  diagramId,
  mermaidCode,
  caption,
  sourceRef,
  clickableNodes = {},
  theme = "dark",
}: ArchitectureDiagramProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [rendered, setRendered] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const clickableKey = JSON.stringify(clickableNodes);

  useEffect(() => {
    let mounted = true;
    setRendered(false);
    setError(null);
    renderMermaid(mermaidCode, theme)
      .then((svg) => {
        if (!mounted || !containerRef.current) return;
        // Mermaid's strict renderer produces the SVG; no document HTML is injected here.
        containerRef.current.innerHTML = svg;
        // Draw at the natural extent so the labels keep the size Mermaid gave
        // them; a wider diagram scrolls instead of shrinking into illegibility.
        normalizeMermaidSvg(containerRef.current);
        const nodes = containerRef.current.querySelectorAll<HTMLElement>("[id]");
        nodes.forEach((node) => {
          const nodeId = node.getAttribute("id");
          const target = nodeId ? clickableNodes[nodeId] : undefined;
          if (!target) return;
          node.style.cursor = "pointer";
          node.addEventListener("click", () => {
            if (target.startsWith("#")) document.querySelector(target)?.scrollIntoView({ behavior: "smooth" });
            else window.location.href = target;
          });
        });
        setRendered(true);
      })
      .catch((reason: unknown) => {
        if (mounted) setError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => { mounted = false; };
  }, [diagramId, mermaidCode, theme, clickableKey]);

  return (
    <IllustrationFigure title={title} sourceRef={sourceRef} caption={caption} role="Diagram · not normative">
      <div data-diagram-id={diagramId} data-mermaid-code={mermaidCode}>
        {error ? (
          <div className="rounded border border-amber-500/40 bg-amber-500/5 p-4" role="alert">
            <p className="text-sm font-medium text-amber-300">This diagram could not be rendered. Its source notation is preserved below.</p>
            <pre className="mt-3 overflow-x-auto text-xs leading-6 text-amber-100">{error}</pre>
            <pre className="mt-3 max-h-80 overflow-auto border-t border-slate-800 pt-3 text-xs leading-6 text-slate-300">{mermaidCode}</pre>
          </div>
        ) : (
          <div className="relative overflow-x-auto">
            {!rendered && <div className="flex h-20 items-center justify-center text-xs text-slate-500">Rendering diagram…</div>}
            <div ref={containerRef} className="min-w-fit [&_svg]:h-auto" />
          </div>
        )}
      </div>
    </IllustrationFigure>
  );
}

export const SUBSYSTEM_COLORS = {
  perception: "#06b6d4",
  evidence: "#a855f7",
  inference: "#f59e0b",
  belief: "#10b981",
  adaptive: "#ef4444",
  causal: "#ec4899",
  memory: "#6366f1",
  training: "#8b5cf6",
  sensors: "#14b8a6",
  compute: "#f97316",
} as const;

export function getSubsystemColor(subsystem: keyof typeof SUBSYSTEM_COLORS): string {
  return SUBSYSTEM_COLORS[subsystem] || "#64748b";
}
