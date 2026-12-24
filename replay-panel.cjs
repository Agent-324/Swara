const { chromium } = require('playwright-core'),
  assert = require('node:assert/strict');
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const mode = process.argv[2];
assert.ok(['old', 'new'].includes(mode));
const dir = process.cwd() + '/.asr-panel/accuracy/';
(async () => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const p = await browser.newPage(),
      errors = [],
      failures = [],
      frames = [];
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('websocket', (ws) =>
      ws.on('framereceived', ({ payload }) => {
        const d = JSON.parse(payload);
        if (d.final) frames.push([d.onset, d.last, d.frame]);
      }),
    );
    p.on('response', (r) => {
      if (r.url().includes('/local-review/') && !r.ok()) failures.push(r.status());
    });
    await p.goto('http://127.0.0.1:8765/');
    await p.waitForFunction(
      () =>
        !document.querySelector('#review option[value=full]').disabled &&
        el('engine').value === 'gama',
      null,
      { timeout: 90000 },
    );
    if (mode === 'old') {
      await p.selectOption('#engine', 'gama');
      await p.selectOption('#review', 'full');
      await p.setChecked('#filter', true);
    }
    assert.deepEqual(
      await p.evaluate(() => [
        el('engine').value,
        el('review').value,
        el('language').value,
        el('filter').checked,
      ]),
      ['gama', 'full', 'auto', true],
    );
    await p.evaluate(() => {
      window.events = [];
      document.addEventListener('speech-final', (e) =>
        events.push([e.detail.text, parseInt(el('finalText').textContent)]),
      );
    });
    const file = dir + mode + '.jsonl';
    const done = new Set(
      fs.existsSync(file)
        ? fs
            .readFileSync(file, 'utf8')
            .trim()
            .split('\n')
            .filter(Boolean)
            .map((s) => JSON.parse(s).sha)
        : [],
    );
    for (const { id, sha } of JSON.parse(fs.readFileSync(dir + 'panel.json'))) {
      if (done.has(sha)) continue;
      const wav = fs.readFileSync(dir + id + '.wav');
      const offset = wav.indexOf('data', 12);
      assert.ok(offset >= 12);
      const pcm = wav.subarray(offset + 8, offset + 8 + wav.readUInt32LE(offset + 4));
      assert.equal(createHash('sha256').update(pcm).digest('hex'), sha);
      failures.length = frames.length = 0;
      await p.setInputFiles('#clip', dir + id + '.wav');
      await p.evaluate(() => (events.length = 0));
      await p.click('#replay');
      await p.waitForFunction(() => !context, null, { timeout: 35000 });
      const events = await p.evaluate(() => window.events);
      assert.deepEqual(errors, []);
      assert.equal(events.length, await p.locator('#lines > p').count());
      fs.appendFileSync(
        file,
        JSON.stringify({ id, sha, frames, events, failures, text: events.map((x) => x[0]).join(' ') }) + '\n',
      );
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
