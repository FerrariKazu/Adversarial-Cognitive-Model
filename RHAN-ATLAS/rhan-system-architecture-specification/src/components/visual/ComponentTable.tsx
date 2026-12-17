import React from "react";

export interface ComponentTableRow {
  component: string;
  responsibility: string;
  inputs: string[];
  outputs: string[];
  dependencies: string[];
  authority?: string;
}

export interface ComponentTableProps {
  title: string;
  columns?: ("component" | "responsibility" | "inputs" | "outputs" | "dependencies" | "authority")[];
  rows: ComponentTableRow[];
  caption?: string;
  sourceRef?: string;
}

function Cell({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <td className={`px-3 py-2 text-sm text-slate-300 ${className}`}>{children}</td>;
}

function HeaderCell({ children }: { children: React.ReactNode }) {
  return (
    <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wider text-slate-400 border-b border-slate-700">
      {children}
    </th>
  );
}

function ListCell({ items }: { items: string[] }) {
  if (items.length === 0) return <Cell><span className="text-slate-500">—</span></Cell>;
  return (
    <Cell>
      <ul className="space-y-1 text-xs">
        {items.map((item, i) => (
          <li key={i} className="flex items-center gap-1">
            <span className="h-1 w-1 rounded-full bg-slate-500" />
            <code className="rounded bg-slate-800 px-1 text-cyan-200">{item}</code>
          </li>
        ))}
      </ul>
    </Cell>
  );
}

export function ComponentTable({
  title,
  columns = ["component", "responsibility", "inputs", "outputs", "dependencies", "authority"],
  rows,
  caption,
  sourceRef,
}: ComponentTableProps) {
  const columnLabels: Record<string, string> = {
    component: "Component",
    responsibility: "Responsibility",
    inputs: "Inputs",
    outputs: "Outputs",
    dependencies: "Dependencies",
    authority: "Authority",
  };

  const visibleColumns = columns.filter((c) => c !== "authority" || rows.some((r) => r.authority));

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/30 overflow-hidden">
      <div className="border-b border-slate-800 px-4 py-3">
        <h3 className="text-lg font-semibold text-white">{title}</h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-slate-900/50">
            <tr>
              {visibleColumns.map((col) => (
                <HeaderCell key={col}>{columnLabels[col]}</HeaderCell>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i} className={i % 2 === 0 ? "bg-slate-900/30" : ""}>
                {visibleColumns.map((col) => {
                  switch (col) {
                    case "component":
                      return (
                        <Cell key="component" className="font-mono font-semibold text-cyan-200">
                          {row.component}
                        </Cell>
                      );
                    case "responsibility":
                      return <Cell key="responsibility">{row.responsibility}</Cell>;
                    case "inputs":
                      return <ListCell key="inputs" items={row.inputs} />;
                    case "outputs":
                      return <ListCell key="outputs" items={row.outputs} />;
                    case "dependencies":
                      return <ListCell key="dependencies" items={row.dependencies} />;
                    case "authority":
                      return (
                        <Cell key="authority">
                          {row.authority ? (
                            <span className="rounded-full border border-slate-600 bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                              {row.authority}
                            </span>
                          ) : (
                            <span className="text-slate-500">—</span>
                          )}
                        </Cell>
                      );
                    default:
                      return <Cell key={col}><span className="text-slate-500">—</span></Cell>;
                  }
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(caption || sourceRef) && (
        <div className="px-4 py-3 border-t border-slate-800 text-xs text-slate-500">
          {caption && <p>{caption}</p>}
          {sourceRef && (
            <p className="mt-1 font-mono text-slate-600">
              Source: {sourceRef}
            </p>
          )}
        </div>
      )}
    </div>
  );
}