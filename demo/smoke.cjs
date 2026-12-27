// Default to loopback. Use --tunnel only with the synthetic fixtures to
// exercise the remote HTTPS/WSS route. No physical microphone is accessed.
const { chromium } = require("playwright-core");
const fs = require("node:fs");
const assert = require("node:assert/strict");
async function join(browser, url, lang) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const input = new AudioContext();
      window.input = input;
      await input.resume();
      const out = input.createMediaStreamDestination();
      window.feed = async (b64) => {
        const source = input.createBufferSource();
        source.buffer = await input.decodeAudioData(
          Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer,
        );
        source.connect(out);
        source.start();
        return source.buffer.duration;
      };
      return out.stream;
    };
    window.heard = 0;
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      if (
        this.context !== window.input &&
        this.buffer?.duration > 0.2 &&
        this.buffer.getChannelData(0).some((v) => Math.abs(v) > 0.01)
      )
        window.heard++;
      return start.apply(this, args);
    };
  });
  await page.goto(url);
  assert.equal(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    true,
  );
  await page.selectOption("#lang", lang);
  await page.check("#consent");
  await page.check("#voice");
  await page.click("#join");
  return page;
}
(async () => {
  const b = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--mute-audio", "--autoplay-policy=no-user-gesture-required"],
  });
  try {
    const host = await b.newPage();
    await host.goto("http://127.0.0.1:8779");
    const tunnel = process.argv.includes("--tunnel");
    const links = await host
      .locator(tunnel ? "[data-link]" : "a")
      .evaluateAll((els) => els.map((el) => el.dataset.link || el.href));
    assert.equal(links.length, 2);
    assert.ok(
      links.every((x) =>
        tunnel
          ? /^https:\/\/[a-z0-9-]+\.trycloudflare\.com\/#/.test(x)
          : x.startsWith("http://127.0.0.1:8778/#"),
      ),
    );
    assert.ok(
      await host
        .locator("img")
        .evaluateAll((els) => els.every((e) => e.naturalWidth > 0)),
    );
    const a = await join(b, links[0], "en");
    const c = await join(b, links[1], "ml");
    for (const p of [a, c])
      await p.waitForFunction(
        () => document.querySelector("#state").textContent === "Connected",
        null,
        { timeout: 15000 },
      );
    const duplicate = await join(b, links[1], "ml");
    await duplicate.waitForFunction(() =>
      document.querySelector("#notice").textContent.includes("Seat in use"),
    );
    for (const [speaker, listener, name, lang] of [
      [a, c, "live-mt/en-13", "ml"],
      [c, a, "cloud/synthetic-2", "en"],
    ]) {
      const wav = fs
        .readFileSync(".asr-panel/" + name + ".wav")
        .toString("base64");
      const before = Date.now();
      const duration = await speaker.evaluate((w) => window.feed(w), wav);
      await listener.waitForFunction(
        () =>
          document.querySelector("article:not(.mine) b") && window.heard > 0,
        null,
        { timeout: 25000 },
      );
      const delay = Date.now() - before - Math.round(1000 * duration);
      const replay = listener.locator("article:not(.mine) .replay");
      assert.deepEqual(
        (await replay.allTextContents()).map((t) => t.split(" ")[0]),
        ["Original", "Translation"],
      );
      await replay.first().click();
      await replay.last().click();
      assert.ok(await listener.evaluate(() => window.heard >= 3));
      console.log("Approximate delay after input WAV ended (ms)", delay);
      const line = listener.locator("article:not(.mine) b").first();
      assert.equal(await line.getAttribute("lang"), lang);
      console.log("Received translated speech", lang, await line.innerText());
    }
    await a.click("#mute");
    assert.equal(await a.innerText("#mute"), "Unmute mic");
    await a.click("#end");
    await c.waitForFunction(
      () => document.querySelector("#state").textContent === "Call ended",
    );
    for (const page of [a, c])
      assert.equal(await page.locator("article").count(), 0);
    console.log("Call closed on both sides");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e.message.replace(/https?:\/\/\S+/g, "[link]"));
  process.exitCode = 1;
});
