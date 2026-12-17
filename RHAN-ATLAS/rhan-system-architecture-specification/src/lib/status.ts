import { DOCS } from "./docs";

export type GateState = "pass" | "fail" | "notrun" | "unknown";

export interface GateRow {
  id: string;
  requirement: string;
  evidence: string;
  state: GateState;
  detail: string;
}

export interface CapabilityRow {
  name: string;
  level: string;
  evidence: string;
}

export interface StatusSnapshot {
  acceptanceVersion: string;
  acceptanceDate: string;
  implementationVersion: string;
  implementationDate: string;
  gates: GateRow[];
}

function cleanCell(value: string): string {
  return value.replace(/\*\*/g, "").replace(/`/g, "").trim();
}

function classifyGate(statusCell: string): GateState {
  const lead = cleanCell(statusCell).trimStart();
  if (/^PASS\b/i.test(lead)) return "pass";
  if (/^FAIL\b/i.test(lead)) return "fail";
  if (/^NOT RUN\b/i.test(lead)) return "notrun";
  return "unknown";
}

function readVersion(content: string | undefined, label: "Version" | "Date"): string {
  if (!content) return "unknown";
  const match = new RegExp(`\\*\\*${label}:\\*\\*\\s*([^\\n*]+)`).exec(content);
  return match?.[1].replace(/\s*·.*$/, "").trim() || "unknown";
}

export function getGateRows(): GateRow[] {
  const content = DOCS.find((doc) => doc.file === "14_VALIDATION/ACCEPTANCE_MATRIX.md")?.content;
  if (!content) return [];
  const rows: GateRow[] = [];
  const seen = new Set<string>();
  for (const line of content.split("\n")) {
    const match = /^\|\s*(G\d)\s*\|/.exec(line);
    if (!match || seen.has(match[1])) continue;
    const cells = line.split("|").map((cell) => cell.trim());
    if (cells.length < 5) continue;
    seen.add(match[1]);
    rows.push({
      id: match[1],
      requirement: cleanCell(cells[2]),
      evidence: cleanCell(cells[3]),
      state: classifyGate(cells[4]),
      detail: cleanCell(cells[4]),
    });
  }
  return rows;
}

export function getGate(id: string): GateRow {
  return getGateRows().find((gate) => gate.id === id) ?? {
    id,
    requirement: "Not present in the current Acceptance Matrix",
    evidence: "",
    state: "unknown",
    detail: "UNKNOWN",
  };
}

export function getGateCounts(): Record<GateState, number> {
  const counts: Record<GateState, number> = { pass: 0, fail: 0, notrun: 0, unknown: 0 };
  for (const gate of getGateRows()) counts[gate.state] += 1;
  return counts;
}

export function getStatusSnapshot(): StatusSnapshot {
  const acceptance = DOCS.find((doc) => doc.file === "14_VALIDATION/ACCEPTANCE_MATRIX.md")?.content;
  const implementation = DOCS.find((doc) => doc.file === "IMPLEMENTATION_STATUS.md")?.content;
  return {
    acceptanceVersion: readVersion(acceptance, "Version"),
    acceptanceDate: readVersion(acceptance, "Date"),
    implementationVersion: readVersion(implementation, "Version"),
    implementationDate: readVersion(implementation, "Date"),
    gates: getGateRows(),
  };
}

export function getCapability(name: string): CapabilityRow {
  const content = DOCS.find((doc) => doc.file === "IMPLEMENTATION_STATUS.md")?.content;
  if (content) {
    for (const line of content.split("\n")) {
      if (!line.startsWith("|")) continue;
      const cells = line.split("|").map((cell) => cell.trim());
      if (cells.length < 4 || cleanCell(cells[1]).toLowerCase() !== name.toLowerCase()) continue;
      return { name, level: cleanCell(cells[2]), evidence: cleanCell(cells[3]) };
    }
  }
  return { name, level: "Unknown", evidence: "Not present in the current IMPLEMENTATION_STATUS.md" };
}

export function gateLabel(state: GateState): string {
  if (state === "pass") return "PASS";
  if (state === "fail") return "FAIL";
  if (state === "notrun") return "NOT RUN";
  return "UNKNOWN";
}
