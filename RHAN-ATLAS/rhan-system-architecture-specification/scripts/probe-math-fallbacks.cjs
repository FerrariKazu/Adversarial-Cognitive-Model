const path = require('node:path');
const React = require('react');
const katex = require('katex');
const { renderToStaticMarkup } = require('react-dom/server');
const { loadTsModule } = require('../tests/load-module.cjs');

const generator = require(path.resolve('scripts/build-docs-index.cjs'));
const bundle = generator.generateBundle();
const mod = loadTsModule('src/components/Markdown.tsx');
const Markdown = mod.Markdown ?? mod.default;
const { notationToLatex } = loadTsModule('src/lib/math.ts');

const seen = new Map();
for (const doc of bundle.docs) {
  const html = renderToStaticMarkup(React.createElement(Markdown, { source: doc.content }));
  const matches = [...html.matchAll(/data-math-fallback="true"[^>]*>([^<]*)/g)];
  for (const match of matches) {
    const original = match[1];
    if (seen.has(original)) continue;
    const latex = notationToLatex(original);
    let message = 'no error';
    try {
      katex.renderToString(latex, { throwOnError: true, strict: 'ignore', output: 'html' });
    } catch (error) {
      message = String(error.message).split('\n')[0];
    }
    seen.set(original, { latex, message, file: doc.file });
  }
}

for (const [original, info] of seen) {
  console.log('---');
  console.log('ORIG :', original.slice(0, 120));
  console.log('LATEX:', info.latex.slice(0, 140));
  console.log('ERR  :', info.message.slice(0, 140));
}
console.log('\ndistinct fallbacks:', seen.size);
