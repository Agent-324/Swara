// A local WebRTC call between two Chrome tabs, with synthetic microphones only.
const { chromium } = require('playwright-core');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const extra = process.argv.includes('--extra');
const dir = extra ? '.asr-panel/tts/call-extra' : '.asr-panel/tts/call';
const cases = extra
  ? [
      [3, 'ml', 'en'],
      [7, 'ta', 'en'],
      [10, 'hi', 'en'],
      [16, 'en', 'ml'],
      [15, 'en', 'ta'],
      [18, 'en', 'hi'],
    ]
  : [
      [2, 'ml', 'en'],
      [5, 'ta', 'en'],
      [9, 'hi', 'en'],
      [13, 'en', 'ml'],
      [14, 'en', 'ta'],
      [17, 'en', 'hi'],
    ];
async function connect(browser) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error(e));
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const input = new AudioContext();
      await input.resume();
      const out = input.createMediaStreamDestination();
      window.feed = async (b64) => {
        const audio = input.createBufferSource();
        audio.buffer = await input.decodeAudioData(
          Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer,
        );
        audio.connect(out);
        const ended = new Promise((resolve) => {
          audio.onended = () => resolve(true);
        });
        audio.start();
        return ended;
      };
      return out.stream;
    };
    const request = window.fetch;
    window.fetch = (path, options) => {
      if (path === '/speak') window.promptBlob = options.body;
      return request(path, options);
    };
    window.turns = [];
    document.addEventListener('translation-final', (e) => {
      window.last = e.detail;
      window.speechEnd = performance.now() - e.detail.tail;
    });
    document.addEventListener('voice-scheduled', (e) =>
      window.turns.push({
        ...e.detail,
        mt: window.last.tail,
        mtCost: window.last.ms,
        early: window.last.early,
        text: window.last.text,
        translation: window.last.translation,
      }),
    );
  });
  await page.goto('http://127.0.0.1:8765/');
  await page.click('#call summary');
  return page;
}
(async () => {
  fs.mkdirSync(dir, { recursive: true });
  const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: [
      '--mute-audio',
      '--autoplay-policy=no-user-gesture-required',
      '--disable-background-timer-throttling',
    ],
  });
  const records = [];
  try {
    const caller = await connect(browser),
      p = await connect(browser);
    await caller.click('#invite');
    await caller.waitForFunction(() => el('outgoing').value);
    await p.fill('#incoming', await caller.inputValue('#outgoing'));
    await p.click('#answer');
    await p.waitForFunction(() => el('outgoing').value);
    await caller.fill('#incoming', await p.inputValue('#outgoing'));
    await caller.click('#connect');
    await p.waitForFunction(
      () =>
        peer.connectionState === 'connected' &&
        !el('listen').disabled &&
        el('engine').value === 'gama' &&
        !el('target').disabled,
      null,
      { timeout: 120000 },
    );
    await p.check('#playVoice');
    await p.waitForFunction(() => voice.enabled || !el('playVoice').checked, null, {
      timeout: 100000,
    });
    assert.ok(await p.evaluate(() => voice.enabled), await p.innerText('#voiceStatus'));
    // Observe non-silent Web Audio output even with Chrome's hardware output muted.
    await p.evaluate(() => {
      const ctx = voice.output;
      const analyser = ctx.createAnalyser();
      const create = ctx.createBufferSource.bind(ctx);
      ctx.createBufferSource = () => {
        const node = create();
        node.connect(analyser);
        return node;
      };
      const samples = new Float32Array(analyser.fftSize);
      document.addEventListener('voice-scheduled', () => {
        const turn = window.turns.at(-1);
        const start = performance.now();
        const poll = setInterval(() => {
          analyser.getFloatTimeDomainData(samples);
          if (samples.some((x) => Math.abs(x) > 0.005)) {
            turn.rendered = Math.round(performance.now() - window.speechEnd);
            clearInterval(poll);
          } else if (performance.now() - start > 5000) clearInterval(poll);
        }, 10);
      });
    });
    await p.click('#listen');
    await p.waitForFunction(() => el('progress').textContent.startsWith('Listening'));
    console.log(
      await p.evaluate(() => [el('language').value, el('review').value, el('filter').checked]),
    );
    for (const [id, src, target] of cases) {
      const path =
        src === 'en'
          ? '.asr-panel/live-mt/en-' + id + '.wav'
          : '.asr-panel/cloud/synthetic-' + id + '.wav';
      await p.selectOption('#target', target);
      await p.evaluate(() => (window.turns = []));
      const receive = p
        .waitForResponse((r) => r.url().endsWith('/speak'), { timeout: 18000 })
        .catch(() => null);
      await caller.evaluate((data) => window.feed(data), fs.readFileSync(path).toString('base64'));
      const response = await receive;
      if (!response?.ok())
        throw Error(
          JSON.stringify([
            id,
            response?.status(),
            await p.innerText('#progress'),
            await p.innerText('#voiceStatus'),
            await p.innerText('#lines'),
          ]),
        );
      const wav = await response.body();
      assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
      fs.writeFileSync(dir + '/' + id + '.wav', wav);
      const request = Buffer.from(
        await p.evaluate(async () => {
          const bytes = new Uint8Array(await window.promptBlob.arrayBuffer());
          let data = '';
          for (let i = 0; i < bytes.length; i += 8192)
            data += String.fromCharCode(...bytes.subarray(i, i + 8192));
          return btoa(data);
        }),
        'base64',
      );
      fs.writeFileSync(dir + '/' + id + '.f32', request.subarray(request.indexOf(10) + 1));
      await p.waitForFunction(() => turns.length > 0 && !voice.sources.size, null, {
        timeout: 15000,
      });
      const turns = await p.evaluate(() => window.turns);
      assert.equal(turns.length, 1);
      assert.ok(turns[0].rendered > 0);
      assert.equal(turns[0].target, target);
      records.push({ id, src, ...turns[0] });
      console.log(records.at(-1));
      fs.writeFileSync(dir + '/timing.json', JSON.stringify(records));
    }
    await caller.click('#end');
    await p.waitForFunction(() => !peer);
    assert.ok(
      await p.evaluate(() => !voice.enabled && !voice.sources.size && !el('playVoice').checked),
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
