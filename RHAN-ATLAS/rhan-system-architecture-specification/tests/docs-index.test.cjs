const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');

const generator = require('../scripts/build-docs-index.cjs');

test('generator exposes a deterministic in-memory build', () => {
  assert.equal(typeof generator.generateBundle, 'function');
  assert.equal(typeof generator.renderBundle, 'function');
  const first = generator.generateBundle();
  const second = generator.generateBundle();
  assert.equal(generator.renderBundle(first), generator.renderBundle(second));
});

test('every blueprint Markdown file is embedded byte-for-byte with a unique route', () => {
  const { docs, sourceRoot } = generator.generateBundle();
  const expected = [];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.name === 'rhan-system-architecture-specification') continue;
      const absolute = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(absolute);
      else if (entry.name.endsWith('.md')) expected.push(path.relative(sourceRoot, absolute).replaceAll(path.sep, '/'));
    }
  }
  walk(sourceRoot);
  assert.equal(docs.length, expected.length);
  assert.deepEqual(docs.map((doc) => doc.file).sort(), expected.sort());
  assert.equal(new Set(docs.map((doc) => doc.num)).size, docs.length);
  for (const doc of docs) {
    assert.equal(doc.content, fs.readFileSync(path.join(sourceRoot, doc.file), 'utf8'), doc.file);
    assert.match(doc.contentHash, /^[0-9a-f]{64}$/);
    assert.ok(['match', 'mismatch', 'unregistered'].includes(doc.manifestStatus));
  }
});

test('the bundle uses current acceptance evidence, not the stale v1.5 snapshot', () => {
  const { docs } = generator.generateBundle();
  const acceptance = docs.find((doc) => doc.file === '14_VALIDATION/ACCEPTANCE_MATRIX.md');
  assert.ok(acceptance);
  assert.match(acceptance.content, /Version:\*\* 1\.9/);
  assert.match(acceptance.content, /G3[\s\S]*?PASS/);
  assert.match(acceptance.content, /G4[\s\S]*?FAIL/);
});

test('serialized bundle cannot terminate an inline script through source text', () => {
  const output = generator.renderBundle(generator.generateBundle());
  assert.ok(!output.includes('</script>'));
  assert.ok(!output.includes('EOFILE'));
});
