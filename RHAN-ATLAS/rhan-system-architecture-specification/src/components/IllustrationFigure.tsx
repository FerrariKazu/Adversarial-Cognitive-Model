import type { ReactNode } from "react";
import { SourceLink } from "./AuthoritativeEquation";
import { RichText } from "./MathText";

export function sourceFiles(sourceRef?: string): string[] {
  if (!sourceRef) return [];
  return sourceRef.split(",").map((file) => file.trim().replace(/\s+§.*$/, "")).filter(Boolean);
}

export function IllustrationFigure({
  title,
  children,
  sourceRef,
  caption,
  role = "Illustration · not normative",
  className = "",
}: {
  title: string;
  children: ReactNode;
  sourceRef?: string;
  caption?: string;
  role?: string;
  className?: string;
}) {
  const sources = sourceFiles(sourceRef);
  return (
    <figure className={`my-8 min-w-0 max-w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-900/30 ${className}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-800 px-4 py-3 sm:px-5">
        <h3 className="text-base font-semibold text-white">{title}</h3>
        <span className="text-[11px] text-slate-500">{role}</span>
      </div>
      <div className="min-w-0 max-w-full overflow-x-auto p-4 sm:p-5">{children}</div>
      {(caption || sources.length > 0) && (
        <figcaption className="border-t border-slate-800 px-4 py-3 text-xs leading-6 text-slate-400 sm:px-5">
          {caption && <RichText text={caption} />}
          {sources.length > 0 && (
            <span className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-slate-500">
              <span>Source:</span>
              {sources.map((file, index) => (
                <span key={file} className="inline-flex items-center gap-2">
                  {index > 0 && <span aria-hidden="true">·</span>}
                  <SourceLink file={file} />
                </span>
              ))}
            </span>
          )}
        </figcaption>
      )}
    </figure>
  );
}
