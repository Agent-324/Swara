const { chromium } = require('playwright-core');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const root = '.asr-panel/live-mt';
const rows = fs.readFileSync('translation/calls.tsv', 'utf8').trim().split(/\r?\n/);
fs.mkdirSync(root, { recursive: true });
const speakers = process.argv.includes('--speakers');
const fixed = process.argv.includes('--pair');
const mixed = process.argv.includes('--mixed');
const panel = speakers
  ? fs
      .readFileSync('.asr-panel/mix20.tsv', 'utf8')
      .trim()
      .split(/\r?\n/)
      .map((line) => line.split('\t'))
  : null;
const cases = speakers
  ? panel.map((_, i) => i)
  : [2, 5, 10, 3, 7, 9, 13, 14, 15, 16, 17, 18, 25, 26, 27, 28, 29, 30];
(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const p = await b.newPage();
    p.on('pageerror', (e) => console.error(e.message));
    await p.goto('http://127.0.0.1:8765/');
    await p.waitForFunction(() => el('engine').value === 'gama' && !el('target').disabled, null, {
      timeout: 120000,
    });
    assert.deepEqual(
      await p.evaluate(() => [el('review').value, el('language').value, el('filter').checked]),
      ['full', 'auto', true],
    );
    await p.evaluate(() => {
      document.addEventListener('speech-final', (e) => window.spoken.push(e.detail.text));
      document.addEventListener('translation-final', (e) => window.translated.push(e.detail));
    });
    const off = process.argv.includes('--off');
    const results = [];
    for (const id of cases) {
      if (mixed && !speakers && id > 12) continue;
      const [source, target] = speakers ? [panel[id][1], 'en'] : rows[id].split('\t');
      const file = speakers
        ? '.asr-panel/' + panel[id][0]
        : source === 'en'
          ? root + '/en-' + id + '.wav'
          : '.asr-panel/cloud/synthetic-' + id + '.wav';
      if (!fs.existsSync(file)) {
        console.warn('Missing', file);
        continue;
      }
      if (fixed) await p.selectOption('#language', source);
      await p.selectOption('#target', off ? '' : target);
      await p.setInputFiles('#clip', file);
      await p.evaluate(() => {
        window.spoken = [];
        window.translated = [];
      });
      await p.click('#replay');
      await p.waitForFunction(() => !context, null, { timeout: 45000 });
      await p.waitForFunction(
        () =>
          ![...document.querySelectorAll('.translation')].some(
            (el) => el.textContent === 'Translating…',
          ),
        null,
        { timeout: 12000 },
      );
      const result = await p.evaluate(() => ({
        spoken,
        translated,
        first: parseInt(el('firstText').textContent),
        tail: parseInt(el('finalText').textContent),
      }));
      console.log(
        id,
        result.first,
        result.tail,
        ...result.translated.map((t) => [t.tail, t.early, t.context]),
      );
      results.push({ id, ...result });
      fs.writeFileSync(
        root +
          '/' +
          (speakers ? 'speakers-' : mixed ? 'mixed-' : '') +
          (fixed ? 'pair-' : '') +
          (off ? 'asr.json' : 'integrated.json'),
        JSON.stringify(results, null, 2),
      );
      if (!result.spoken.length) console.warn('No speech for ' + id);
      assert.equal(
        result.translated.length,
        off ? 0 : result.spoken.length,
        'Missing or duplicate translation for ' + id,
      );
    }
    assert.ok(results.length, 'No fixtures available');
    assert.ok(
      results.every((r) => r.spoken.length),
      'Missing speech',
    );
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
