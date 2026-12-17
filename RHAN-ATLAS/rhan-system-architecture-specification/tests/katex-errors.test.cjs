const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const { loadTsModule } = require('./load-module.cjs');

test('every blueprint document renders without a KaTeX error', () => {
  const generator = require(path.resolve(__dirname, '..', 'scripts', 'build-docs-index.cjs'));
  const bundle = generator.generateBundle();
  const markdownModule = loadTsModule('src/components/Markdown.tsx');
  const Markdown = markdownModule.Markdown ?? markdownModule.default;

  const failures = [];
  for (const doc of bundle.docs) {
    const html = renderToStaticMarkup(React.createElement(Markdown, { source: doc.content }));
    if (html.includes('katex-error')) {
      const errors = [...html.matchAll(/class="katex-error"[^>]*>([^<]*)/g)].map((m) => m[1].slice(0, 90));
      failures.push({ file: doc.file, errors });
    }
  }
  assert.deepEqual(failures, [], `KaTeX errors in ${failures.length} document(s)`);
});
