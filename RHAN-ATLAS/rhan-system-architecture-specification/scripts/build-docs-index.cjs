#!/usr/bin/env node
// Deterministically embed the RHAN-ATLAS blueprint in the documentation portal.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { globSync } = require('glob');

const PROJECT_ROOT = path.resolve(__dirname, '..');
const DEFAULT_SOURCE_ROOT = path.resolve(PROJECT_ROOT, '../../RHAN-ATLAS');
const OUTPUT_FILE = path.resolve(PROJECT_ROOT, 'src/lib/generated-docs.ts');
const PORTAL_PREFIX = 'rhan-system-architecture-specification/';

const ROOT_ORDER = [
  'MASTER_SPECIFICATION.md',
  'IMPLEMENTATION_STATUS.md',
  'CONSISTENCY_REPORT.md',
  'VERIFICATION_LOG.md',
  'README.md',
  'RHAN-ATLAS_DOCUMENTATION_COMPLETION_REPORT.md',
];

const DIRECTORY_GROUPS = [
  ['00_PROJECT_CHARTER', 'Project Charter', 'L0_ROOT'],
  ['01_REPOSITORY_AUDIT', 'Repository Audit', 'L0_ROOT'],
  ['02_SYSTEM_ARCHITECTURE', 'System Architecture', 'L0_ROOT'],
  ['03_PERCEPTION', 'Perception', 'L0_ROOT'],
  ['04_OBSERVATION_AND_EVIDENCE', 'Observation & Evidence', 'L0_ROOT'],
  ['05_PROBABILISTIC_INFERENCE', 'Probabilistic Inference', 'L0_ROOT'],
  ['06_BELIEF_AND_WORLD_MODEL', 'Belief & World Model', 'L0_ROOT'],
  ['07_ADAPTIVE_INTELLIGENCE', 'Adaptive Intelligence', 'L0_ROOT'],
  ['08_CAUSAL_REASONING', 'Causal Reasoning', 'L0_ROOT'],
  ['09_MEMORY', 'Memory', 'L0_ROOT'],
  ['10_TRAINING', 'Training', 'L0_ROOT'],
  ['11_SOFTWARE_ENGINEERING', 'Software Engineering', 'L0_ROOT'],
  ['12_SCHEMAS', 'Schemas', 'L0_ROOT'],
  ['13_AUDIT_AND_REPRODUCIBILITY', 'Audit & Reproducibility', 'L0_ROOT'],
  ['14_VALIDATION', 'Validation', 'L0_ROOT'],
  ['15_IMPLEMENTATION_ROADMAP', 'Implementation Roadmap', 'L0_ROOT'],
  ['16_ARCHITECTURE_DECISIONS', 'Architecture Decisions', 'L2_ADR'],
  ['17_RESEARCH_TRACEABILITY', 'Research Traceability', 'L3_RESEARCH'],
  ['18_REFERENCE_EXAMPLES', 'Reference Examples', 'L3_RESEARCH'],
  ['19_LIMITATIONS_AND_DEFERRED_CAPABILITIES', 'Limitations & Deferred', 'L3_RESEARCH'],
];

const GROUP_BY_DIRECTORY = new Map(DIRECTORY_GROUPS.map(([directory, group, authority]) => [directory, { group, authority }]));

function sha256(text) {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

function slugify(text) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
}

function cleanHeading(text) {
  return text.replace(/[\[\]()]/g, '').trim();
}

function extractDocument(file, content) {
  const headings = [];
  const diagrams = [];
  const lines = content.split('\n');
  let title = path.basename(file, '.md').replaceAll('_', ' ');
  let inFence = false;
  let fenceLanguage = '';
  let fenceLines = [];
  let currentSection = '';

  for (const line of lines) {
    const fence = /^```\s*([\w-]*)\s*$/.exec(line.trim());
    if (fence) {
      if (!inFence) {
        inFence = true;
        fenceLanguage = fence[1].toLowerCase();
        fenceLines = [];
      } else {
        if (fenceLanguage === 'mermaid') {
          const titleLine = fenceLines.find((l) => /^\s*%%\s*title:\s*/i.test(l));
          const extractedTitle = titleLine
            ? titleLine.replace(/^\s*%%\s*title:\s*/i, '').trim()
            : currentSection || `${title} — Diagram ${diagrams.length + 1}`;
          diagrams.push({ title: extractedTitle, code: fenceLines.join('\n') });
        }
        inFence = false;
        fenceLanguage = '';
        fenceLines = [];
      }
      continue;
    }
    if (inFence) {
      fenceLines.push(line);
      continue;
    }
    const heading = /^(#{1,4})\s+(.+?)\s*#*\s*$/.exec(line);
    if (!heading) continue;
    const level = heading[1].length;
    const text = heading[2].trim();
    if (level === 1 && title === path.basename(file, '.md').replaceAll('_', ' ')) title = text;
    if (level <= 3) currentSection = text;
    headings.push({ level, text, id: slugify(cleanHeading(text)) });
  }

  const words = content.split(/\s+/).filter(Boolean).length;
  return { title, headings, diagrams, words, minutes: Math.max(1, Math.ceil(words / 220)) };
}

function compareFiles(a, b) {
  const aRoot = !a.includes('/');
  const bRoot = !b.includes('/');
  if (aRoot && bRoot) {
    const ai = ROOT_ORDER.indexOf(a);
    const bi = ROOT_ORDER.indexOf(b);
    if (ai !== -1 || bi !== -1) return (ai === -1 ? ROOT_ORDER.length : ai) - (bi === -1 ? ROOT_ORDER.length : bi) || a.localeCompare(b);
  }
  if (aRoot !== bRoot) return aRoot ? -1 : 1;
  const aDir = a.split('/')[0];
  const bDir = b.split('/')[0];
  if (aDir !== bDir) return aDir.localeCompare(bDir, undefined, { numeric: true });
  return a.localeCompare(b, undefined, { numeric: true });
}

function parseManifest(text) {
  const entries = new Map();
  for (const line of text.split('\n')) {
    const match = /^([0-9a-f]{64})\s+[*]?(.+)$/.exec(line.trim());
    if (!match) continue;
    const file = match[2].replace(/^\.\//, '');
    entries.set(file, match[1]);
  }
  return entries;
}

function generateBundle(sourceRoot = DEFAULT_SOURCE_ROOT) {
  const manifestPath = path.join(sourceRoot, 'MANIFEST.sha256');
  const manifestText = fs.existsSync(manifestPath) ? fs.readFileSync(manifestPath, 'utf8') : '';
  const recordedHashes = parseManifest(manifestText);
  const files = globSync('**/*.md', { cwd: sourceRoot, nodir: true })
    .map((file) => file.replaceAll(path.sep, '/'))
    .filter((file) => !file.startsWith(PORTAL_PREFIX))
    .sort(compareFiles);

  const docs = files.map((file, index) => {
    const content = fs.readFileSync(path.join(sourceRoot, file), 'utf8');
    const extracted = extractDocument(file, content);
    const directory = file.includes('/') ? file.split('/')[0] : 'ROOT';
    const group = GROUP_BY_DIRECTORY.get(directory) ?? { group: directory === 'ROOT' ? 'Root Documents' : directory, authority: 'L0_ROOT' };
    const authority = file.startsWith('00_PROJECT_CHARTER/SOURCE_AUTHORITY/verbatim/') ? 'L1_SPEC' : group.authority;
    const contentHash = sha256(content);
    const manifestHash = recordedHashes.get(file) ?? '';
    return {
      num: String(index).padStart(2, '0'),
      file,
      title: extracted.title,
      group: group.group,
      content,
      headings: extracted.headings,
      diagrams: extracted.diagrams,
      words: extracted.words,
      minutes: extracted.minutes,
      category: directory,
      authority,
      manifestHash,
      contentHash,
      manifestStatus: !manifestHash ? 'unregistered' : manifestHash === contentHash ? 'match' : 'mismatch',
    };
  });

  const docByFile = new Map(docs.map((doc) => [doc.file, doc]));
  const manifest = [...recordedHashes.entries()].map(([file, hash]) => {
    const absolute = path.join(sourceRoot, file);
    const actualHash = fs.existsSync(absolute) ? sha256(fs.readFileSync(absolute, 'utf8')) : '';
    return {
      file,
      hash,
      actualHash,
      status: !actualHash ? 'missing' : actualHash === hash ? 'match' : 'mismatch',
      docNum: docByFile.get(file)?.num,
    };
  });
  const sourceHash = sha256(JSON.stringify(docs.map((doc) => [doc.file, doc.contentHash])));
  return { docs, manifest, manifestText, sourceHash, sourceRoot };
}

function safeJson(value) {
  return JSON.stringify(value, null, 2)
    .replaceAll('<', '\\u003c')
    .replaceAll('\u2028', '\\u2028')
    .replaceAll('\u2029', '\\u2029');
}

function renderBundle(bundle) {
  return `// AUTO-GENERATED BY scripts/build-docs-index.cjs - DO NOT EDIT\n` +
    `import type { Doc, ManifestEntry } from './types';\n\n` +
    `export const GENERATED_SOURCE_HASH = ${JSON.stringify(bundle.sourceHash)};\n\n` +
    `export const GENERATED_DOCS: Doc[] = ${safeJson(bundle.docs)};\n\n` +
    `export const GENERATED_MANIFEST: ManifestEntry[] = ${safeJson(bundle.manifest)};\n\n` +
    `export const GENERATED_MANIFEST_TEXT = ${JSON.stringify(bundle.manifestText)};\n`;
}

function writeBundle(bundle, outputFile = OUTPUT_FILE) {
  const output = renderBundle(bundle);
  const temporary = `${outputFile}.tmp`;
  fs.writeFileSync(temporary, output, 'utf8');
  fs.renameSync(temporary, outputFile);
  return output;
}

function main() {
  const check = process.argv.includes('--check');
  const bundle = generateBundle();
  const expected = renderBundle(bundle);
  if (check) {
    const actual = fs.existsSync(OUTPUT_FILE) ? fs.readFileSync(OUTPUT_FILE, 'utf8') : '';
    if (actual !== expected) {
      console.error(`Documentation bundle is stale: ${path.relative(PROJECT_ROOT, OUTPUT_FILE)}`);
      console.error('Run npm run docs:index and review the generated diff.');
      process.exitCode = 1;
      return;
    }
    console.log(`Documentation bundle is current: ${bundle.docs.length} documents; source ${bundle.sourceHash.slice(0, 12)}…`);
    return;
  }
  writeBundle(bundle);
  const mismatches = bundle.manifest.filter((entry) => entry.status !== 'match').length;
  console.log(`Embedded ${bundle.docs.length} blueprint documents; source ${bundle.sourceHash.slice(0, 12)}…`);
  console.log(`Manifest comparison: ${bundle.manifest.length - mismatches}/${bundle.manifest.length} entries match${mismatches ? `; ${mismatches} need attention` : ''}.`);
}

if (require.main === module) main();

module.exports = { generateBundle, renderBundle, writeBundle, extractDocument, compareFiles, sha256 };
