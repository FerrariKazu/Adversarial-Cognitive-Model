import { useMemo } from "react";
import "katex/dist/katex.min.css";
import { isIdentifierToken, looksLikeMath, notationToLatex } from "../lib/math";
import { renderKatex } from "../lib/katexSafe";

export function MathText({ latex, display = false, className = "", fallback }: { latex: string; display?: boolean; className?: string; fallback?: string }) {
  const html = useMemo(() => renderKatex(latex, display), [display, latex]);

  // An expression KaTeX cannot parse falls back to the source notation. The
  // reader sees plain text instead of a red KaTeX error node.
  if (html === null) {
    const text = fallback ?? latex;
    if (display) return <div className={`math-display ${className}`} data-math-fallback="true" aria-label={text}>{text}</div>;
    return <span className={`math-inline ${className}`} data-math-fallback="true" aria-label={text}>{text}</span>;
  }

  if (display) return <div className={`math-display ${className}`} aria-label={latex} dangerouslySetInnerHTML={{ __html: html }} />;
  return <span className={`math-inline ${className}`} aria-label={latex} dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Notation({ children, display = false, className = "" }: { children: string; display?: boolean; className?: string }) {
  return <MathText latex={notationToLatex(children)} display={display} className={className} fallback={children} />;
}

/**
 * A subscripted token such as `x_{t-1}` or `E_{S~B}` may contain characters
 * that the token pattern must keep together. Truncating it at a `-`, `~` or
 * `|` produces invalid LaTeX (x_{t), so the pattern keeps those characters.
 */
const MATH_TOKEN = /(`[^`]+`|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_{},.+\-~|−/()[\]*]+)/g;

/** Render figure captions and source text without treating paths or schema keys as algebra. */
export function RichText({ text, className = "" }: { text: string; className?: string }) {
  const parts = text.split(/((?<=[.!?])\s+)/).flatMap((sentence) => sentence.split(MATH_TOKEN));
  return (
    <span className={className}>
      {parts.map((part, index) => {
        const backtick = /^`([^`]+)`$/.exec(part);
        const value = backtick?.[1] ?? part;
        if (looksLikeMath(value)) return <Notation key={index}>{value}</Notation>;
        // A schema field or an enum value reads as code. Rendering it as
        // algebra would turn `same_entity` into "same" with the subscript
        // "entity", which changes what the name means.
        if (isIdentifierToken(value)) {
          return <code key={index} className="rounded bg-slate-800/80 px-1 py-0.5 font-mono text-[0.9em] text-cyan-200">{value}</code>;
        }
        if (backtick) return <code key={index} className="rounded bg-slate-800/80 px-1 py-0.5 font-mono text-[0.9em] text-cyan-200">{value}</code>;
        return <span key={index}>{part}</span>;
      })}
    </span>
  );
}
