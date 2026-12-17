// Main docs module - re-exports from generated docs and types
import type { Doc, AuthorityLevel } from './types';
export type { Doc, Heading, DiagramRef, AuthorityLevel, EvidenceLevel } from './types';
export {
  EVIDENCE_LEVELS,
  EVIDENCE_COLORS,
  slugify,
  cleanHeading
} from './types';

import { GENERATED_DOCS } from './generated-docs';
import { GENERATED_MANIFEST } from './generated-docs';
import { GENERATED_MANIFEST_TEXT } from './generated-docs';
import { GENERATED_SOURCE_HASH } from './generated-docs';

// Build navigation groups from actual document distribution
const DIRECTORY_GROUPS: { name: string; category: string; order: number; authority: AuthorityLevel }[] = [
  { name: "Project Charter", category: "00_PROJECT_CHARTER", order: 0, authority: "L1_SPEC" },
  { name: "Repository Audit", category: "01_REPOSITORY_AUDIT", order: 1, authority: "L0_ROOT" },
  { name: "System Architecture", category: "02_SYSTEM_ARCHITECTURE", order: 2, authority: "L0_ROOT" },
  { name: "Perception", category: "03_PERCEPTION", order: 3, authority: "L0_ROOT" },
  { name: "Observation & Evidence", category: "04_OBSERVATION_AND_EVIDENCE", order: 4, authority: "L0_ROOT" },
  { name: "Probabilistic Inference", category: "05_PROBABILISTIC_INFERENCE", order: 5, authority: "L0_ROOT" },
  { name: "Belief & World Model", category: "06_BELIEF_AND_WORLD_MODEL", order: 6, authority: "L0_ROOT" },
  { name: "Adaptive Intelligence", category: "07_ADAPTIVE_INTELLIGENCE", order: 7, authority: "L0_ROOT" },
  { name: "Causal Reasoning", category: "08_CAUSAL_REASONING", order: 8, authority: "L0_ROOT" },
  { name: "Memory", category: "09_MEMORY", order: 9, authority: "L0_ROOT" },
  { name: "Training", category: "10_TRAINING", order: 10, authority: "L0_ROOT" },
  { name: "Software Engineering", category: "11_SOFTWARE_ENGINEERING", order: 11, authority: "L0_ROOT" },
  { name: "Schemas", category: "12_SCHEMAS", order: 12, authority: "L0_ROOT" },
  { name: "Audit & Reproducibility", category: "13_AUDIT_AND_REPRODUCIBILITY", order: 13, authority: "L0_ROOT" },
  { name: "Validation", category: "14_VALIDATION", order: 14, authority: "L0_ROOT" },
  { name: "Implementation Roadmap", category: "15_IMPLEMENTATION_ROADMAP", order: 15, authority: "L0_ROOT" },
  { name: "Architecture Decisions", category: "16_ARCHITECTURE_DECISIONS", order: 16, authority: "L2_ADR" },
  { name: "Research Traceability", category: "17_RESEARCH_TRACEABILITY", order: 17, authority: "L3_RESEARCH" },
  { name: "Reference Examples", category: "18_REFERENCE_EXAMPLES", order: 18, authority: "L3_RESEARCH" },
  { name: "Limitations & Deferred", category: "19_LIMITATIONS_AND_DEFERRED_CAPABILITIES", order: 19, authority: "L3_RESEARCH" },
];

export const GROUPS = DIRECTORY_GROUPS
  .map(g => ({
    name: g.name,
    nums: GENERATED_DOCS.filter(d => d.category === g.category).map(d => d.num),
    category: g.category,
    authority: g.authority,
  }))
  .filter(g => g.nums.length > 0);

// Add ROOT group if there are root docs
const rootNums = GENERATED_DOCS.filter(d => d.category === "ROOT").map(d => d.num);
if (rootNums.length > 0) {
  GROUPS.unshift({ name: "Root Documents", nums: rootNums, category: "ROOT", authority: "L0_ROOT" });
}

export const DOCS = GENERATED_DOCS;
export const MANIFEST = GENERATED_MANIFEST;
export const MANIFEST_TEXT = GENERATED_MANIFEST_TEXT;
export const SOURCE_HASH = GENERATED_SOURCE_HASH;

export function getDoc(num: string): Doc | undefined {
  return GENERATED_DOCS.find(d => d.num === num);
}

export function search(query: string): { doc: Doc; score: number; snippet: string }[] {
  if (!query.trim()) return [];
  const terms = query.toLowerCase().split(/\s+/).filter(t => t.length > 1);
  const results: { doc: Doc; score: number; snippet: string }[] = [];
  for (const doc of GENERATED_DOCS) {
    let score = 0;
    let bestSnippet = "";
    const content = doc.content.toLowerCase();
    for (const term of terms) {
      const idx = content.indexOf(term);
      if (idx >= 0) {
        score += 1;
        if (!bestSnippet) {
          const start = Math.max(0, idx - 80);
          const end = Math.min(content.length, idx + 120);
          bestSnippet = "…" + doc.content.slice(start, end) + "…";
        }
      }
      if (doc.title.toLowerCase().includes(term)) score += 3;
      for (const h of doc.headings) {
        if (h.text.toLowerCase().includes(term)) score += 2;
      }
    }
    if (score > 0) {
      results.push({ doc, score, snippet: bestSnippet });
    }
  }
  return results.sort((a, b) => b.score - a.score);
}