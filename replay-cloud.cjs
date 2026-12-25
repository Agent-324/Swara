const { chromium } = require('playwright-core'),
  fs = require('node:fs'),
  assert = require('node:assert/strict');
const dir = process.cwd() + '/.asr-panel/cloud/';
(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const p = await b.newPage();
    await p.route('**/*', (route) =>
      new URL(route.request().url()).origin === 'http://127.0.0.1:8765'
        ? route.continue()
        : route.abort(),
    );
    await p.goto('http://127.0.0.1:8765/');
    await p.waitForFunction(() => el('engine').value === 'gama', null, { timeout: 120000 });
    assert.deepEqual(
      await p.evaluate(() => [el('review').value, el('language').value, el('filter').checked]),
      ['full', 'auto', true],
    );
    const { device } = await p.evaluate(async () => await (await fetch('/engines')).json());
    const file = dir + 'local-' + device + '.jsonl';
    const seen = new Set(
      fs.existsSync(file)
        ? fs
            .readFileSync(file, 'utf8')
            .trim()
            .split('\n')
            .map((row) => JSON.parse(row).id)
        : [],
    );
    await p.evaluate(() => {
      window.finals = [];
      document.addEventListener('speech-final', (e) => window.finals.push(e.detail.text));
    });
    for (const id of [2, 5, 10, 3, 7, 9]) {
      if (seen.has(id) || !fs.existsSync(dir + 'synthetic-' + id + '.wav')) continue;
      await p.setInputFiles('#clip', dir + 'synthetic-' + id + '.wav');
      await p.evaluate(() => (window.finals.length = 0));
      await p.click('#replay');
      await p.waitForFunction(() => !context, null, { timeout: 45000 });
      const r = await p.evaluate(() => ({
        output: finals.join(' '),
        first: parseInt(el('firstText').textContent),
        tail: parseInt(el('finalText').textContent),
      }));
      assert.ok(
        r.output && Number.isFinite(r.first) && Number.isFinite(r.tail),
        'Incomplete replay ' + id,
      );
      console.log(id, r.first, r.tail);
      fs.appendFileSync(file, JSON.stringify({ id, ...r }) + '\n');
    }
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
