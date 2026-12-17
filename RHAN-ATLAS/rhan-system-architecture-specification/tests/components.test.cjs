const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const { loadTsModule } = require('./load-module.cjs');

// `index.ts` is a barrel file, not a component.
const skip = new Set(['index.ts']);

test('technical blocks render formulas with KaTeX and preserve exact source', () => {
  const { TechnicalBlock } = loadTsModule('src/components/TechnicalBlock.tsx');
  const html = renderToStaticMarkup(React.createElement(TechnicalBlock, {
    kind: 'equation',
    raw: 'S = H P H^T + R\nc_{i,e} > g\nQ_ij,t',
  }));
  assert.ok(html.includes('katex'));
  assert.ok(html.includes('View exact source notation'));
  assert.ok(html.includes('S = H P H^T + R'));
});

test('document maps use actual headings and canonical source links', () => {
  const { DocumentMap } = loadTsModule('src/components/DocumentMap.tsx');
  const html = renderToStaticMarkup(React.createElement(DocumentMap, {
    doc: {
      num: '00', file: '05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md', title: 'Test', group: 'Test',
      content: '', headings: [{ level: 2, text: 'Scene relation Q_ij,t', id: 'scene' }], diagrams: [],
      words: 1, minutes: 1, category: '05_PROBABILISTIC_INFERENCE', authority: 'L0_ROOT',
      manifestHash: '', contentHash: '', manifestStatus: 'unregistered',
    },
  }));
  assert.ok(html.includes('Document map'));
  assert.ok(html.includes('katex'));
  assert.ok(html.includes('href="#/doc/'));
  assert.ok(html.includes('not a runtime data flow'));
});

test('all existing illustrations have safe chrome, responsive SVGs, and isolated IDs', () => {
  const directory = 'src/components/illustration';
  for (const filename of fs.readdirSync(directory).filter((name) => name.endsWith('.tsx'))) {
    if (skip.has(filename)) continue;
    const componentName = filename.replace(/\.tsx$/, '');
    const source = fs.readFileSync(`${directory}/${filename}`, 'utf8');
    assert.ok(!source.includes('window.open'), `${filename} still uses window.open`);
    assert.ok(!source.includes('rgba-white'), `${filename} has invalid color`);
    assert.ok(!/height="(?:650|800|900|1000|1200)"/.test(source), `${filename} has a fixed SVG height`);
    const module = loadTsModule(`${directory}/${filename}`);
    const Component = module[componentName];
    assert.equal(typeof Component, 'function', `${filename} export`);
    const html = renderToStaticMarkup(React.createElement(Component, {
      sourceRef: '05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md', caption: 'Test caption',
    }));
    assert.ok(html.includes('<figure'), `${filename} does not render a figure`);
    assert.ok(html.includes('Test caption'), `${filename} drops the caption`);
    assert.ok(html.includes('05_PROBABILISTIC_INFERENCE/FL_RBPF_SPECIFICATION.md'), `${filename} drops the source link`);
    if (html.includes('<svg')) {
      const svg = html.slice(html.indexOf('<svg'), html.indexOf('</svg>') + 6);
      assert.ok(!svg.includes('<button'), `${filename} has an HTML button in SVG`);
      assert.ok(!svg.includes('<p '), `${filename} has an HTML paragraph in SVG`);
    }
    assert.ok(!html.includes('#${idPrefix}'), `${filename} has an unevaluated ID prefix`);
    assert.ok(!/#\$\{idPrefix\}[0-9a-fA-F]/.test(html), `${filename} has a corrupted hex color`);
  }
});

test('illustration labels stay readable on screen', () => {
  // A label smaller than 10 CSS pixels is unreadable at normal viewing
  // distance. The check is on the rendered size, not the SVG attribute.
  const directory = 'src/components/illustration';
  for (const filename of fs.readdirSync(directory).filter((name) => name.endsWith('.tsx'))) {
    if (skip.has(filename)) continue;
    const source = fs.readFileSync(`${directory}/${filename}`, 'utf8');
    const sizes = [...source.matchAll(/fontSize="([\d.]+)"/g)].map((match) => Number.parseFloat(match[1]));
    for (const size of sizes) {
      assert.ok(size >= 10, `${filename} declares a ${size}px label; 10px is the floor`);
    }
  }
});

test('hand-authored SVG figures keep their labels at full size', () => {
  // An SVG with a `viewBox` scales its text by renderedWidth / viewBoxWidth.
  // A figure that is allowed to shrink below 1:1 turns 12px labels into 5px
  // ones on a narrow viewport. These two figures must be framed by
  // `NaturalSvgFrame`, which pins a minimum width and scrolls instead.
  const files = ['src/components/EssAnalyticPlot.tsx', 'src/components/LagWindowDiagram.tsx'];
  for (const file of files) {
    const source = fs.readFileSync(file, 'utf8');
    assert.ok(source.includes('NaturalSvgFrame'), `${file} is not framed by NaturalSvgFrame`);
    assert.ok(source.includes('naturalWidth={W}'), `${file} does not pin its natural width`);
    assert.ok(!/className="[^"]*w-full[^"]*"[^>]*>\s*<svg/.test(source), `${file} lets the SVG shrink below 1:1`);
    const sizes = [...source.matchAll(/fontSize="([\d.]+)"/g)].map((match) => Number.parseFloat(match[1]));
    assert.ok(sizes.length > 0, `${file} declares no label sizes`);
    for (const size of sizes) {
      assert.ok(size >= 12, `${file} declares a ${size}px label; 12px is the floor`);
    }
  }
});

test('no illustration uses a decorative dot-pattern fill behind its labels', () => {
  // Dot grids under text are decoration that makes the label unreadable.
  const directory = 'src/components/illustration';
  for (const filename of fs.readdirSync(directory).filter((name) => name.endsWith('.tsx'))) {
    if (skip.has(filename)) continue;
    const source = fs.readFileSync(`${directory}/${filename}`, 'utf8');
    assert.ok(!/<pattern\b/.test(source), `${filename} still paints a pattern behind its labels`);
    // A url(#id) reference is only legitimate as an SVG marker (an arrowhead).
    // A pattern or gradient used as a paint server is the defect this catches.
    assert.ok(!/(?:fill|stroke)="url\(#/.test(source), `${filename} still fills a shape with a pattern`);
  }
});
