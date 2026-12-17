import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import Mermaid from "./Mermaid";
import { Notation } from "./MathText";
import { TechnicalBlock } from "./TechnicalBlock";
import { cleanHeading, slugify } from "../lib/docs";
import { looksLikeMath } from "../lib/math";
import { preprocessMarkdown } from "../lib/markdownMath";

function textOf(node: React.ReactNode): string {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (React.isValidElement(node)) return textOf((node.props as any).children);
  return "";
}

type BlockKind = "pipeline" | "ascii" | "equation" | "schema" | "code";

function classifyBlock(raw: string, lang?: string): BlockKind {
  if (lang && !["text", "math", "schema", "equation"].includes(lang.toLowerCase())) {
    return "code";
  }
  const lines = raw
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  // Box-drawing ASCII schematics
  if (/[┌┐└┘│─►▼▲◄├┤┬┴┼]/.test(raw)) {
    return "ascii";
  }

  // Linear arrow-flow pipelines (e.g. "RGB Observation\n → preprocess ...\n → ViT-B/14 ...")
  const arrowLines = lines.filter((l) => l.startsWith("→") || l.includes(" → "));
  if (lines.length >= 2 && arrowLines.length >= Math.max(2, Math.floor(lines.length * 0.5)) && !/[{}]/.test(raw)) {
    return "pipeline";
  }

  // Struct / schema definitions (e.g. "BeliefSnapshot { ... }")
  if (lang === "schema" || /^\w[\w<>]*\s*\{/.test(raw.trim()) || (raw.includes("{") && raw.includes(": ") && !raw.includes("="))) {
    return "schema";
  }

  // Mathematical specification / equation blocks
  if (
    lang === "math" ||
    lang === "equation" ||
    /[=∑Σ∏Π≤≥∈∝≈≠]|φ_|λ|Δt|w_t|P\^\(|S\s*=\s*H|F\(Δt\)|Q\(Δt\)|R_ub|N_max|ε_tail/.test(raw)
  ) {
    return "equation";
  }

  return "code";
}

function renderPipelineBlock(raw: string) {
  // Split into sequential stages: either lines starting with "→" or segments separated by " → "
  const rawLines = raw
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  const steps: string[] = [];
  for (const line of rawLines) {
    if (line.startsWith("→")) {
      steps.push(line.replace(/^→\s*/, "").trim());
    } else if (line.includes(" → ")) {
      for (const seg of line.split(/\s*→\s*/)) {
        if (seg.trim()) steps.push(seg.trim());
      }
    } else {
      steps.push(line);
    }
  }

  return (
    <div className="my-6 overflow-hidden rounded-xl border border-slate-800 bg-slate-900/50">
      <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/80 px-4 py-2 text-[11px] font-medium uppercase tracking-wider text-cyan-300/90">
        <span>Data &amp; Processing Flow</span>
        <span className="text-slate-500">{steps.length} stages</span>
      </div>
      <div className="flex flex-col gap-2 p-4">
        {steps.map((step, i) => (
          <div key={i} className="flex items-start gap-3">
            <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-cyan-500/40 bg-cyan-500/10 font-mono text-[11px] font-semibold text-cyan-300">
              {i + 1}
            </span>
            <div className="min-w-0 flex-1 rounded-lg border border-slate-800/90 bg-slate-950/70 px-3 py-2 font-mono text-[12.5px] leading-relaxed text-slate-200">
              {step}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function renderEquationBlock(raw: string) {
  return <TechnicalBlock raw={raw} kind="equation" />;
}

const heading =
  (Tag: "h1" | "h2" | "h3" | "h4", cls: string) =>
  ({ children }: any) => {
    const id = slugify(cleanHeading(textOf(children)));
    return (
      <Tag id={id} className={`scroll-mt-24 ${cls}`}>
        {children}
      </Tag>
    );
  };

const components: any = {
  h1: heading("h1", "mb-6 mt-2 text-3xl font-semibold tracking-tight text-white sm:text-4xl"),
  h2: heading(
    "h2",
    "mb-4 mt-12 border-b border-slate-800 pb-2.5 text-2xl font-semibold tracking-tight text-white",
  ),
  h3: heading("h3", "mb-3 mt-8 text-lg font-semibold text-cyan-200"),
  h4: heading("h4", "mb-2 mt-6 text-base font-semibold text-slate-100"),
  p: ({ children }: any) => <p className="my-4 max-w-[74ch] leading-[1.75] text-slate-300">{children}</p>,
  ul: ({ children }: any) => (
    <ul className="my-4 max-w-[74ch] list-disc space-y-2 pl-6 leading-[1.7] text-slate-300 marker:text-cyan-400">
      {children}
    </ul>
  ),
  ol: ({ children }: any) => (
    <ol className="my-4 max-w-[74ch] list-decimal space-y-2 pl-6 leading-[1.7] text-slate-300 marker:text-cyan-400">
      {children}
    </ol>
  ),
  li: ({ children }: any) => <li className="pl-1">{children}</li>,
  strong: ({ children }: any) => <strong className="font-semibold text-white">{children}</strong>,
  em: ({ children }: any) => <em className="text-slate-200">{children}</em>,
  hr: () => <hr className="my-10 border-slate-800" />,
  blockquote: ({ children }: any) => {
    const txt = textOf(children);
    const isWarn = /prohibited|warning|caution|fail|not run|do not/i.test(txt.slice(0, 120));
    const borderCls = isWarn ? "border-amber-500 bg-amber-500/5" : "border-cyan-500 bg-cyan-500/5";
    return (
      <blockquote className={`my-6 max-w-[74ch] rounded-r-xl border-l-4 ${borderCls} px-5 py-2 text-slate-200`}>
        {children}
      </blockquote>
    );
  },
  a: ({ children, href }: any) => (
    <a href={href} className="text-cyan-400 underline decoration-cyan-400/40 underline-offset-2 hover:text-cyan-300">
      {children}
    </a>
  ),
  table: ({ children }: any) => (
    <div className="my-6 min-w-0 max-w-full overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/50">
      <table className="w-full border-collapse text-left text-sm">{children}</table>
    </div>
  ),
  thead: ({ children }: any) => <thead className="border-b border-slate-800 bg-slate-900/90 text-slate-200">{children}</thead>,
  tr: ({ children }: any) => (
    <tr className="border-b border-slate-800/70 last:border-0 even:bg-slate-900/30">{children}</tr>
  ),
  th: ({ children }: any) => (
    <th className="whitespace-nowrap px-3.5 py-2.5 text-xs font-semibold uppercase tracking-wide text-slate-200">
      {children}
    </th>
  ),
  td: ({ children }: any) => (
    <td className="px-3.5 py-2.5 align-top leading-6 text-slate-300">{children}</td>
  ),
  pre: ({ children }: any) => {
    const child = React.Children.toArray(children)[0] as any;
    const cn: string = child?.props?.className ?? "";
    if (cn.includes("language-mermaid")) return <>{children}</>;

    const lang = /language-(\w+)/.exec(cn)?.[1];
    const raw = textOf(child?.props?.children ?? children);
    const kind = classifyBlock(raw, lang);

    if (kind === "pipeline") return renderPipelineBlock(raw);
    if (kind === "equation") return renderEquationBlock(raw);

    return (
      <TechnicalBlock
        raw={raw}
        kind={kind === "ascii" ? "ascii" : kind === "schema" ? "schema" : "code"}
        title={kind === "code" && lang ? lang.toUpperCase() : undefined}
      />
    );
  },
  code: ({ className, children }: any) => {
    if (className?.includes("language-mermaid")) {
      return <Mermaid code={String(children).replace(/\n$/, "")} />;
    }
    if (className) return <code className="font-mono">{children}</code>;
    const value = String(children);
    if (looksLikeMath(value)) return <Notation>{value}</Notation>;
    return (
      <code className="rounded bg-slate-800/80 px-1.5 py-0.5 font-mono text-[0.85em] text-cyan-200">
        {children}
      </code>
    );
  },
};

export default function Markdown({ source }: { source: string }) {
  const prepared = React.useMemo(() => {
    const cleaned = source.replace(/^\*\*Audience:\*\*.*Implementation team.*$/gim, "");
    return preprocessMarkdown(cleaned);
  }, [source]);
  return (
    <div className="min-w-0">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: "ignore" }]]}
        components={components}
      >
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
