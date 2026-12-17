import type { Doc } from "../lib/types";
import { IllustrationFigure } from "./IllustrationFigure";
import { FigureNote, ProcessFigure } from "./ProcessFigure";

export function DocumentMap({ doc }: { doc: Doc }) {
  let headings = doc.headings.filter((heading) => heading.level === 2);
  if (headings.length === 0) headings = doc.headings.filter((heading) => heading.level === 3);
  if (headings.length === 0) headings = doc.headings.slice(0, 1);
  const visible = headings.slice(0, 7);
  const remaining = Math.max(0, headings.length - visible.length);

  return (
    <IllustrationFigure
      title="Document map"
      sourceRef={doc.file}
      caption="Sections in source order. Use the map to orient before reading the full contract."
      role="Navigational illustration · not a runtime data flow"
      className="mt-0"
    >
      <ProcessFigure
        steps={visible.map((heading, index) => ({
          id: heading.id || `section-${index}`,
          title: heading.text,
          status: `Section ${index + 1} of ${headings.length}`,
          tone: index === 0 ? "input" : index === visible.length - 1 && remaining === 0 ? "verified" : "context",
        }))}
      />
      {remaining > 0 && <FigureNote>{remaining} more section{remaining === 1 ? "" : "s"} follow in the source document.</FigureNote>}
      <FigureNote>This map is derived from the page headings. It does not infer subsystem relationships or evidence flow.</FigureNote>
    </IllustrationFigure>
  );
}
