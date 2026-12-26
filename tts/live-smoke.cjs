// Only the installed synthetic fixtures, never microphone audio.
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const fs = require('node:fs');
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  let child;
  try {
    const p = await browser.newPage();
    await p.goto('http://127.0.0.1:8765/');
    await p.waitForFunction(() => el('engine').value === 'gama' && !el('target').disabled, null, {
      timeout: 120000,
    });
    assert.deepEqual(await p.evaluate(() => [el('review').value, el('filter').checked]), [
      'full',
      true,
    ]);
    child = spawn(
      process.env.TTS_PYTHON || '.gama-env/Scripts/python.exe',
      ['-X', 'utf8', 'tts/worker.py'],
      { stdio: ['pipe', 'pipe', 'inherit'] },
    );
    const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    assert.equal((await lines.next()).value, 'READY');
    await p.exposeFunction('synthesizeFixture', async (item) => {
      child.stdin.write(JSON.stringify(item) + '\n');
      const next = await lines.next();
      assert.ok(!next.done, 'TTS stopped');
      return JSON.parse(next.value);
    });
    await p.evaluate(() => {
      document.addEventListener('translation-final', async (e) => {
        const { text, translation, tail } = e.detail;
        const id = window.fixtureId;
        const start = performance.now();
        const packet = await window.synthesizeFixture({ id, text, translation });
        window.packets.push({
          id,
          tail,
          ...packet,
          total: Math.round(tail + performance.now() - start),
        });
      });
    });
    const records = [];
    for (const [id, source, target] of [
      [2, 'ml', 'en'],
      [5, 'ta', 'en'],
      [9, 'hi', 'en'],
      [13, 'en', 'ml'],
      [14, 'en', 'ta'],
      [17, 'en', 'hi'],
    ]) {
      const file =
        source === 'en'
          ? '.asr-panel/live-mt/en-' + id + '.wav'
          : '.asr-panel/cloud/synthetic-' + id + '.wav';
      await p.selectOption('#language', source);
      await p.selectOption('#target', target);
      await p.evaluate((id) => {
        window.fixtureId = id;
        window.packets = [];
      }, id);
      await p.setInputFiles('#clip', file);
      await p.click('#replay');
      await p.waitForFunction(() => !context && window.packets.length === 1, null, {
        timeout: 45000,
      });
      const packet = await p.evaluate(() => window.packets[0]);
      records.push(packet);
      console.log(packet);
      fs.writeFileSync('.asr-panel/tts/live/timing.json', JSON.stringify(records));
    }
  } finally {
    child?.stdin.end();
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
