import { looksLikeMath, notationToLatex } from "./math";
import { isRenderableMath } from "./katexSafe";

/**
 * A bare RHAN token such as `Q_ij,t`, `x_{t-1}` or `E_{S~B}`. The pattern
 * keeps the characters that can appear inside a subscript; truncating a token
 * at `-`, `~` or `|` produces invalid LaTeX (x_{t). The table delimiter `|`
 * is deliberately excluded so a candidate can never span two table cells.
 */
const BARE_NOTATION = /(?<![A-Za-z0-9_/.-])([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_{},.+\-~|−/()[\]*]+)(?![A-Za-z0-9_/.-])/g;

/** A GFM delimiter row such as `|---|---|` or `--- | ---`. */
function isDelimiterRow(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed || !/-{2,}/.test(trimmed)) return false;
  return /^[|\s:-]+$/.test(trimmed);
}

/**
 * Whether a line belongs to a GFM table. Table rows get inline bare-notation
 * math only: injecting display math into a cell would let an unclosed `$$`
 * swallow the following rows into a single KaTeX error node.
 */
export function isTableLine(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  if (/^\s*\|/.test(line)) return true;
  if (isDelimiterRow(line)) return true;
  const next = lines[index + 1] ?? "";
  // Pipe-less GFM header row, e.g. "Gate | Status" followed by "--- | ---".
  return isDelimiterRow(next) && next.includes("|") && line.includes("|");
}

/**
 * Convert LaTeX \[ ... \] and \( ... \) delimiters plus bare RHAN notation
 * into KaTeX input, while leaving fenced code, inline code spans and GFM
 * table structure intact.
 *
 * Every conversion is scoped to a single line, so a math block can never
 * extend past the line that produced it, and every emitted expression is
 * validated with KaTeX before it is written.
 */
function preprocessPart(part: string): string {
  const stash: string[] = [];
  // Newlines are held as a sentinel so a protected region cannot change the
  // line structure used for table detection.
  const keep = (value: string) => {
    stash.push(value.replace(/\n/g, "\u0001"));
    return `\u0000KEEP${stash.length - 1}\u0000`;
  };

  // Protect explicit author math first: it may span lines.
  let text = part.replace(/\\\[([\s\S]*?)\\\]/g, (match, inner) => {
    const latex = String(inner).trim();
    return isRenderableMath(latex) ? keep(`$$\n${latex}\n$$`) : keep(match);
  });
  text = text.replace(/\\\(([\s\S]*?)\\\)/g, (match, inner) => {
    const latex = String(inner).trim();
    return isRenderableMath(latex) ? keep(`$${latex}$`) : keep(match);
  });
  // Protect inline code spans. A CommonMark code span may span lines, so the
  // pattern accepts newlines; an unescaped `$` inside one would otherwise be
  // read as inline math.
  text = text.replace(/(`[^`]+`)/g, (match) => keep(match));

  const lines = text.split("\n");
  const tableFlags = lines.map((_, index) => isTableLine(lines, index));

  const output = lines
    .map((line, index) => {
      const trimmed = line.trim();
      const hasProtectedRegion = /\u0000KEEP\d+\u0000/.test(trimmed);

      // A standalone formula on its own line becomes display math. Table
      // rows never do: a `$$` opened inside a cell corrupts the table.
      if (
        !tableFlags[index] &&
        !hasProtectedRegion &&
        trimmed.length > 0 &&
        !/^[#|*\-`>]/.test(trimmed) &&
        /[=<>^]/.test(trimmed) &&
        looksLikeMath(trimmed)
      ) {
        const latex = notationToLatex(trimmed);
        if (isRenderableMath(latex)) return `$$\n${latex}\n$$`;
      }

      return line
        .split(/(\$\$[\s\S]*?\$\$|\$[^$\n]+\$)/g)
        .map((chunk, chunkIndex) => {
          if (chunkIndex % 2 === 1) return chunk;
          return chunk.replace(BARE_NOTATION, (candidate) => {
            if (!looksLikeMath(candidate)) return candidate;
            const latex = notationToLatex(candidate);
            return isRenderableMath(latex) ? `$${latex}$` : candidate;
          });
        })
        .join("");
    })
    .join("\n");

  return output
    .replace(/\u0000KEEP(\d+)\u0000/g, (_match, slot) => stash[Number(slot)])
    .replace(/\u0001/g, "\n");
}

/**
 * Convert LaTeX \[ ... \] and \( ... \) delimiters outside code blocks/spans
 * into $$ ... $$ and $ ... $ so remark-math + rehype-katex render them.
 */
export function preprocessMarkdown(source: string): string {
  // Split on fenced code blocks (```...```) so code examples stay untouched
  const fenceParts = source.split(/(```[\s\S]*?```)/g);
  return fenceParts.map((part, index) => (index % 2 === 1 ? part : preprocessPart(part))).join("");
}
