const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { loadTsModule } = require('./load-module.cjs');

const { preprocessMarkdown } = loadTsModule('src/lib/markdownMath.ts');

test('a table row is never turned into a display-math block', () => {
  const source = [
    '| Gate | Requirement | Status |',
    '|---|---|---|',
    '| G4 | Synthetic end-to-end posterior | `harness/g4.py`; 1000 T=1 cases, 200 T=2 cases; after C1-C: `report.json` | FAIL |',
    '| G5 | Visual encoder meets thresholds | `WAVE_03_TRACEABILITY.md` | NOT RUN |',
  ].join('\n');
  const prepared = preprocessMarkdown(source);
  assert.ok(!prepared.includes('$$'), 'no display math may be injected into a table');
  assert.ok(prepared.includes('| G5 | Visual encoder meets thresholds |'));
  assert.ok(prepared.includes('| G4 | Synthetic end-to-end posterior |'));
});

test('display math is scoped to the line that produced it', () => {
  const source = [
    'S = H P H^T + R',
    '',
    'The next paragraph must not be swallowed by the formula above.',
  ].join('\n');
  const prepared = preprocessMarkdown(source);
  assert.ok(prepared.includes('$$\nS = H P H^{T} + R\n$$'));
  assert.ok(prepared.includes('The next paragraph must not be swallowed'));
  const mathBlocks = prepared.split('$$').length - 1;
  assert.equal(mathBlocks, 2, 'exactly one balanced display-math block');
});

test('fenced code and inline code spans are left untouched', () => {
  const source = [
    'Inline `L_assoc` stays literal.',
    '',
    '```text',
    'S = H P H^T + R',
    '```',
  ].join('\n');
  const prepared = preprocessMarkdown(source);
  assert.ok(prepared.includes('`L_assoc`'));
  assert.ok(prepared.includes('```text\nS = H P H^T + R\n```'));
  assert.ok(!prepared.includes('$$'));
});

test('explicit LaTeX delimiters survive table rows', () => {
  const source = '| Metric | Value |\n|---|---|\n| Rate | \\(r_{i,e} > g\\) |';
  const prepared = preprocessMarkdown(source);
  assert.ok(prepared.includes('$r_{i,e} > g$'));
});
