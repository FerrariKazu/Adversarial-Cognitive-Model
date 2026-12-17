/*
 * Compare the math detector before and after the identifier rule.
 *
 * The rule under test: a plain `word_word` token whose base is an ordinary
 * English word is a schema identifier, not algebra. Every token whose
 * classification changes must be such an identifier; a genuine formula that
 * stops being algebra is a regression.
 */
const fs = require('node:fs');
const path = require('node:path');
const { loadTsModule } = require('../tests/load-module.cjs');

const ROOT = path.resolve(__dirname, '..');
const BLUEPRINT = path.resolve(ROOT, '..');

const { looksLikeMath, isIdentifierToken } = loadTsModule('src/lib/math.ts');

/* ------------------------------------------------------------------ *
 * The detector as it stood before the identifier rule.
 * ------------------------------------------------------------------ */
const GREEK_TEST = /[Α-Ωα-ωφπλρτΓΣΔξℓθμσαβκχΩε]/;
const ORDINARY_SNAKE_PREFIX =
  /^(?:raw|schema|belief|model|calibration|ontology|producer|encoder|acquisition|entity|detection|evidence|measurement|posterior|prior|canonical|smoothed|normalized|candidate|updated|lag|retained|rejuvenated|world|dependency|version|manifest|source|frame|object|sequence|dataset|annotation|assignment|association|particle|checkpoint|factor|relation|scene|sensor|session|policy|runtime|config|status|error|result|query|holdout|comparator|category|ground|evaluation|training|validation|test|input|output|metadata|resource|decision|action|event|state|trace|hash|artifact|content|payload|image|mask|box|class|color|visibility|geometry|objectness|acquisition|schema)_/i;
const OLD_MATH_WORDS = new Set([
  'exp', 'log', 'ln', 'sin', 'cos', 'tan', 'sqrt', 'diag', 'tr', 'det', 'inv',
  'var', 'cov', 'max', 'min', 'argmin', 'argmax', 'sum', 'prod', 'softmax',
  'sigmoid', 'logsumexp', 'logit', 'id', 'dim', 'rank', 'norm', 'sup', 'inf',
  'abs', 'mod', 'rem', 'hat', 'bar', 'tilde', 'vec', 'mat', 'sym', 'null',
  'none', 'true', 'false',
]);
function oldHasProseWord(text) {
  for (const word of text.match(/[a-z]{3,}/g) ?? []) {
    if (!OLD_MATH_WORDS.has(word)) return true;
  }
  return false;
}
function oldHasBalancedBraces(text) {
  let depth = 0;
  for (const character of text) {
    if (character === '{') depth += 1;
    else if (character === '}') {
      depth -= 1;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}
function oldLooksLikePath(text) {
  if (/(^|[\s(=])\.{0,2}\//.test(text)) return true;
  if (/\.[A-Za-z0-9]{1,6}\b/.test(text) && /[\/\\]/.test(text)) return true;
  return /\.(?:md|json|py|tsx?|cjs|html|sha256|xml|ya?ml|yaml|txt|csv)\b/i.test(text);
}
function oldLooksLikeMath(value) {
  const text = value.trim();
  if (!text || text.length > 240 || /[\\`]/.test(text)) return false;
  if (oldLooksLikePath(text)) return false;
  if (ORDINARY_SNAKE_PREFIX.test(text)) return false;
  if (/^(?:raw_frames|log_weight_inc|factors_>tau)\b/i.test(text)) return false;
  if (/[{}]/.test(text) && !oldHasBalancedBraces(text)) return false;
  const wordCount = text.split(/\s+/).length;
  const hasEquationOperator = /(?:=|<=|>=|<|>|≤|≥|≠|≈|∈|∝|→|\^)/.test(text);
  if (wordCount > 36 || (wordCount > 14 && !hasEquationOperator)) return false;
  const underscoreCount = (text.match(/_/g) ?? []).length;
  if (GREEK_TEST.test(text)) return true;
  if (/_\{/.test(text)) return true;
  if (/\^(?:\([^)]+\)|[A-Za-z0-9]+)/.test(text)) return true;
  if (underscoreCount >= 2) return false;
  if (/^(?:[A-Za-z][A-Za-z0-9]*|[a-z])_/.test(text) && /_(?:\{|[A-Za-z0-9])/.test(text)) return true;
  if (hasEquationOperator && /[A-Za-zΑ-Ωα-ω]/.test(text)) {
    if (oldHasProseWord(text)) return false;
    if (wordCount > 12) return false;
    return true;
  }
  return false;
}

/* ------------------------------------------------------------------ *
 * Scan every blueprint document for candidate tokens.
 * ------------------------------------------------------------------ */
const BARE_NOTATION =
  /(?<![A-Za-z0-9_/.-])([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_{},.+\-~|−/()[\]*]+)(?![A-Za-z0-9_/.-])/g;

function collectMarkdownFiles(dir, acc) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'node_modules') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (full.includes('rhan-system-architecture-specification')) continue;
      collectMarkdownFiles(full, acc);
    } else if (entry.name.endsWith('.md')) {
      acc.push(full);
    }
  }
  return acc;
}

const files = collectMarkdownFiles(BLUEPRINT, []);
const changed = new Map();
let candidates = 0;
let oldMath = 0;

for (const file of files) {
  const text = fs.readFileSync(file, 'utf8');
  for (const match of text.matchAll(BARE_NOTATION)) {
    const token = match[1];
    candidates += 1;
    const before = oldLooksLikeMath(token);
    const after = looksLikeMath(token);
    if (before) oldMath += 1;
    if (before === after) continue;
    const key = token;
    if (!changed.has(key)) {
      changed.set(key, { file: path.relative(BLUEPRINT, file), before, after, identifier: isIdentifierToken(token) });
    }
  }
}

console.log(`files scanned: ${files.length}`);
console.log(`candidate tokens: ${candidates}`);
console.log(`classified as math before: ${oldMath}`);
console.log(`classification changes: ${changed.size}\n`);

const regressions = [];
for (const [token, info] of [...changed.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
  if (info.after === false && !info.identifier) regressions.push([token, info]);
}

if (regressions.length) {
  console.log('REGRESSIONS — a formula stopped being algebra but is not an identifier:');
  for (const [token, info] of regressions) {
    console.log(`  ${token}   (${info.file})`);
  }
} else {
  console.log('No regressions: every token that stopped being algebra is a schema identifier.');
}

console.log('\nchanged tokens:');
for (const [token, info] of [...changed.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
  console.log(`  ${info.before ? 'math' : 'text'} -> ${info.after ? 'math' : 'text'}   ${token}   [${info.file}]`);
}

process.exit(regressions.length ? 1 : 0);
