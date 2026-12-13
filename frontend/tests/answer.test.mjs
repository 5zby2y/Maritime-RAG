import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

let server, Answer;

before(async () => {
  server = await createServer({
    configFile: false,
    envFile: false,
    appType: 'custom',
    esbuild: {jsx: 'automatic'},
    server: {middlewareMode: true, hmr: false, watch: null},
  });
  Answer = (await server.ssrLoadModule('/src/components/Answer.tsx')).default;
});

after(async () => { await server?.close(); });

const render = answer => renderToStaticMarkup(createElement(Answer, {
  answer, prefix: 'turn-7', report: assert.fail,
}));

test('citations resolve within the same turn and point to the first PDF page', () => {
  const html = render({
    answer: '**证据** [S1，S2]',
    citations: [
      {id: 'S1', source_pdf: 'rules 1.pdf', pages: [4, 5]},
      {id: 'S2', url: 'https://example.org/rules'},
    ],
  });
  for (const id of ['S1', 'S2']) {
    assert.ok(html.includes('href="#turn-7-' + id + '"'));
    assert.ok(html.includes('id="turn-7-' + id + '"'));
  }
  assert.match(html, /<strong>证据<\/strong>/);
  assert.ok(html.includes('/api/source?path=rules%201.pdf#page=4'));
  assert.ok(html.includes('href="https://example.org/rules"'));
});

test('answers retain tables, nested lists, literal markup and artifact links', () => {
  const html = render({
    answer: '| 规则 | 页 |\n| --- | --- |\n| 示例 | 2 |\n\n1. 规则\n   - 摘要\n\n<示例>',
    artifacts: [{id: 'result', name: 'result.csv', download_url: '/api/artifacts/result'}],
  });
  assert.match(html, /<th>规则<\/th><th>页<\/th>/);
  assert.match(html, /<td>示例<\/td><td>2<\/td>/);
  assert.match(html, /<ol><li>规则<ul><li>摘要<\/li><\/ul><\/li><\/ol>/);
  assert.ok(html.includes('&lt;示例&gt;'));
  assert.ok(html.includes('href="/api/artifacts/result" download="result.csv"'));
});
