import katex from "katex";

/**
 * Render LaTeX with KaTeX and return null when the expression is invalid.
 *
 * Every math conversion in the portal is checked with this helper before it
 * reaches the renderer, so a malformed conversion degrades to the original
 * notation instead of surfacing a KaTeX error node to the reader.
 */
export function renderKatex(latex: string, displayMode = false): string | null {
  if (!latex || !latex.trim()) return null;
  try {
    return katex.renderToString(latex, {
      displayMode,
      throwOnError: true,
      strict: "ignore",
      output: "html",
      trust: false,
    });
  } catch {
    return null;
  }
}

/** True when the expression is valid LaTeX for KaTeX. */
export function isRenderableMath(latex: string): boolean {
  return renderKatex(latex, false) !== null;
}
