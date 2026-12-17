import { EVIDENCE_LEVELS, EVIDENCE_COLORS, type EvidenceLevel } from "../lib/docs";

interface EvidenceBadgeProps {
  level: EvidenceLevel;
  size?: "sm" | "md" | "lg";
  showLabel?: boolean;
}

export function EvidenceBadge({ level, size = "md", showLabel = true }: EvidenceBadgeProps) {
  const colorClass = EVIDENCE_COLORS[level];
  const sizeClasses = {
    sm: "px-2 py-0.5 text-[10px]",
    md: "px-2.5 py-1 text-xs",
    lg: "px-3 py-1.5 text-sm",
  };

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border ${colorClass} ${sizeClasses[size]}`}>
      {showLabel && <span className="font-medium">{level}</span>}
    </span>
  );
}

interface EvidenceBarProps {
  level: EvidenceLevel;
  label?: string;
  width?: string;
}

export function EvidenceBar({ level, label, width = "100%" }: EvidenceBarProps) {
  const colorClass = EVIDENCE_COLORS[level].replace("bg-", "bg-").replace("text-", "").replace("border-", "");
  const bgColor = `bg-${colorClass.split(" ")[0].replace("bg-", "")}`;

  return (
    <div className="w-full" style={{ width }}>
      {label && <div className="mb-1 text-xs font-medium text-slate-300">{label}</div>}
      <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
        <div
          className={`h-full ${bgColor} transition-all duration-300`}
          style={{ width: getProgress(level) }}
        />
      </div>
      <div className="mt-1 text-xs text-slate-500">{level}</div>
    </div>
  );
}

function getProgress(level: EvidenceLevel): string {
  const index = EVIDENCE_LEVELS.findIndex(l => l.code === level);
  if (index === -1) return "0%";
  // Map to percentage: Not run=0%, Specified=12.5%, Implemented=25%, etc.
  return `${((index + 1) / EVIDENCE_LEVELS.length) * 100}%`;
}

interface CapabilityRowProps {
  capability: string;
  level: EvidenceLevel;
  evidence?: string;
  location?: string;
}

export function CapabilityRow({ capability, level, evidence, location }: CapabilityRowProps) {
  return (
    <tr className="border-b border-slate-800/50 last:border-0 hover:bg-slate-900/30">
      <td className="px-4 py-3 text-sm font-mono text-slate-200">{capability}</td>
      <td className="px-4 py-3">
        <EvidenceBadge level={level} />
      </td>
      <td className="px-4 py-3 text-sm text-slate-400">{evidence || "—"}</td>
      <td className="px-4 py-3 text-xs text-slate-500 font-mono">{location || "—"}</td>
    </tr>
  );
}

export function EvidenceLegend() {
  return (
    <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5">
      {EVIDENCE_LEVELS.map((level) => (
        <div key={level.code} className="flex items-center gap-2">
          <EvidenceBadge level={level.code} size="sm" />
        </div>
      ))}
    </div>
  );
}