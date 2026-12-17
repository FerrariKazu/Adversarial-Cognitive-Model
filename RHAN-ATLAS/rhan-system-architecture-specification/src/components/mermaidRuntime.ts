let mermaidPromise: Promise<typeof import("mermaid").default> | null = null;
let renderQueue: Promise<unknown> = Promise.resolve();
let counter = 0;

function loadMermaid(theme: "dark" | "base") {
  if (!mermaidPromise) {
    mermaidPromise = import("mermaid").then((module) => {
      const mermaid = module.default;
      mermaid.initialize({
        startOnLoad: false,
        theme,
        securityLevel: "strict",
        fontFamily: "ui-sans-serif, system-ui, sans-serif",
        flowchart: { curve: "basis", htmlLabels: true, useMaxWidth: true },
        themeVariables: {
          background: "#020617",
          primaryColor: "#0f172a",
          primaryTextColor: "#e2e8f0",
          primaryBorderColor: "#38bdf8",
          lineColor: "#94a3b8",
          secondaryColor: "#0f172a",
          tertiaryColor: "#0f172a",
          clusterBkg: "#0f172a",
          clusterBorder: "#334155",
          edgeLabelBackground: "#020617",
          titleColor: "#e2e8f0",
          noteBkg: "#1e293b",
          noteTextColor: "#e2e8f0",
          actorBkg: "#0f172a",
          actorBorder: "#38bdf8",
          actorTextColor: "#e2e8f0",
          signalColor: "#cbd5e1",
          signalTextColor: "#cbd5e1",
        },
      });
      return mermaid;
    });
  }
  return mermaidPromise;
}

export function renderMermaid(code: string, theme: "dark" | "base" = "dark"): Promise<string> {
  const id = `rhan-mermaid-${++counter}`;
  const task = renderQueue.catch(() => undefined).then(async () => {
    try {
      const mermaid = await loadMermaid(theme);
      const result = await mermaid.render(id, code);
      return result.svg;
    } catch (error) {
      document.getElementById(`d${id}`)?.remove();
      document.getElementById(id)?.remove();
      throw error;
    }
  });
  renderQueue = task;
  return task;
}

/**
 * Render a Mermaid diagram at its natural size.
 *
 * Mermaid emits an SVG whose viewBox matches the diagram's natural extent. When
 * the SVG is constrained to the column width, the whole drawing — including
 * the text — is scaled down, and a wide flowchart ends up with 4 px labels.
 * Pinning the SVG to its viewBox width keeps one user unit equal to one CSS
 * pixel, so the labels stay at the size Mermaid drew them. A diagram wider
 * than the column scrolls horizontally instead of shrinking.
 */
export function normalizeMermaidSvg(root: ParentNode | null | undefined): void {
  const svg = root?.querySelector?.("svg");
  if (!svg) return;
  const viewBox = svg.viewBox?.baseVal;
  const naturalWidth =
    viewBox && viewBox.width ? viewBox.width : Number.parseFloat(svg.getAttribute("width") ?? "");
  if (!Number.isFinite(naturalWidth) || naturalWidth <= 0) return;
  svg.removeAttribute("width");
  svg.removeAttribute("height");
  svg.style.width = `${naturalWidth}px`;
  svg.style.maxWidth = "none";
  svg.style.height = "auto";
  svg.style.display = "block";
}
