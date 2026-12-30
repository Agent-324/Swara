// Default to loopback. Use --tunnel only with the synthetic fixtures to
// exercise the remote HTTPS/WSS route. No physical microphone is accessed.
const { chromium } = require("playwright-core");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const classroom = process.argv.includes("--classroom");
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
    window.original = 0;
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      if (this.context !== window.input && this.buffer?.sampleRate === 16000)
        window.original++;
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
  if (classroom) {
    assert.ok(await page.isHidden("#voice"));
    if (lang === "en" || process.argv.includes("--review"))
      await page.check("#review");
  } else await page.check("#voice");
  await page.click("#join");
  return page;
}
(async () => {
  const b = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: [
      "--disable-gpu",
      "--mute-audio",
      "--autoplay-policy=no-user-gesture-required",
    ],
  });
  try {
    const host = await b.newPage();
    await host.goto("http://127.0.0.1:8779");
    const tunnel = process.argv.includes("--tunnel");
    const links = await host
      .locator(tunnel ? "main [data-link]" : "main a")
      .evaluateAll((els) => els.map((el) => el.dataset.link || el.href));
    assert.equal(links.length, 2);
    assert.ok(
      links.every((x) =>
        tunnel
          ? /^https:\/\/[a-z0-9-]+\.(?:trycloudflare\.com|(?:app\.)?lhr\.life)\/#/.test(
              x,
            )
          : x.startsWith("http://127.0.0.1:8778/#"),
      ),
    );
    assert.ok(
      await host
        .locator("img")
        .evaluateAll((els) => els.every((e) => e.naturalWidth > 0)),
    );
    const [a, c] = await Promise.all([
      join(b, links[0], "en"),
      join(b, links[1], "ml"),
    ]);
    console.log("Joined two browser seats");
    for (const p of [a, c])
      await p.waitForFunction(
        () => document.querySelector("#state").textContent === "Connected",
        null,
        { timeout: tunnel ? 50000 : 15000 },
      );
    console.log("Both seats connected");
    if (!tunnel) {
      const duplicate = await join(b, links[1], "ml");
      await duplicate.waitForFunction(() =>
        document.querySelector("#notice").textContent.includes("Seat in use"),
      );
    }
    for (const [speaker, listener, name, lang] of [
      [a, c, "live-mt/en-13", "ml"],
      [c, a, "cloud/synthetic-2", "en"],
    ]) {
      const wav = fs
        .readFileSync(".asr-panel/" + name + ".wav")
        .toString("base64");
      const before = Date.now();
      await speaker.bringToFront();
      const tap = await speaker.isVisible("#record");
      if (tap) await speaker.click("#record");
      const duration = await speaker.evaluate((w) => window.feed(w), wav);
      if (tap) {
        await speaker.waitForTimeout(1000 * duration + 300);
        await speaker.click("#record");
      }
      await listener
        .waitForFunction(
          () =>
            document.querySelector("article:not(.mine) b") &&
            (window.heard > 0 || !document.querySelector("#readOption").hidden),
          null,
          { timeout: 25000 },
        )
        .catch(async (e) => {
          for (const p of [speaker, listener])
            console.log(
              await p.evaluate(() => [
                document.querySelector("#state").textContent,
                document.querySelector("#notice").textContent,
                window.input?.state,
                document.querySelectorAll("article").length,
                window.original,
              ]),
            );
          throw e;
        });
      const delay = Date.now() - before - Math.round(1000 * duration);
      const replay = listener.locator("article:not(.mine) .replay");
      if (classroom) {
        await listener.waitForFunction(
          () => window.original > 0 || window.heard > 0,
          null,
          { timeout: 15000 },
        );
        const line = listener.locator("article:not(.mine) b").first();
        assert.equal(await line.getAttribute("lang"), lang);
        assert.ok((await line.innerText()).trim());
        assert.equal(await replay.first().innerText(), "Read aloud");
        await speaker
          .locator("article.mine")
          .first()
          .waitFor({ timeout: 5000 });
        console.log("CPU caption", lang, await line.innerText());
        if (tunnel) {
          const code = await host
            .locator("#review button")
            .getAttribute("data-link");
          const [url, key] = code.split("#");
          const post = (data) =>
            host.request.post(url + "/review", {
              headers: { Authorization: "Bearer " + key },
              data,
            });
          const response = await post({ action: "read" });
          if (!process.argv.includes("--review"))
            assert.equal(response.status(), 409);
          else {
            assert.equal(response.status(), 200);
            const item = await response.json();
            assert.equal(item.target, lang);
            assert.ok(tap ? item.audio === "" : item.audio.length > 4000);
            const translation = "Test review " + lang;
            assert.ok(
              (
                await post({
                  action: "publish",
                  id: item.id,
                  text: item.text,
                  translation,
                })
              ).ok(),
            );
            for (const page of [speaker, listener])
              await page
                .getByText(translation)
                .first()
                .waitFor({ timeout: 8000 });
            console.log("Review received on both seats", lang);
          }
        }
        continue;
      }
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
  console.error(
    e.message
      .split("Call log:")[0]
      .replace(/https?:\/\/\S+/g, "[link]")
      .replace(/Bearer \S+/gi, "[private]"),
  );
  process.exitCode = 1;
});
