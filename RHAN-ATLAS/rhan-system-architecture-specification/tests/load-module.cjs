const Module = require('module');
const path = require('path');
const esbuild = require('esbuild');

require.extensions['.css'] = () => {};

function loadTsModule(relativePath) {
  const entry = path.resolve(__dirname, '..', relativePath);
  const result = esbuild.buildSync({
    entryPoints: [entry],
    bundle: true,
    platform: 'node',
    format: 'cjs',
    write: false,
    external: ['react', 'react-dom', 'react-dom/server', 'katex', '*.css'],
    loader: { '.css': 'empty' },
    logLevel: 'silent',
  });
  const loaded = new Module(entry, module);
  loaded.filename = entry;
  loaded.paths = Module._nodeModulePaths(path.dirname(entry));
  loaded._compile(result.outputFiles[0].text, `${entry}.cjs`);
  return loaded.exports;
}

module.exports = { loadTsModule };
