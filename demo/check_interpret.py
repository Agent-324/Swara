"""Paired real-time phone gateway replay of labeled synthetic speech only."""

import asyncio
import json
import struct
import sys
import time
from pathlib import Path

import modal_call
import numpy as np
import voice_codec
from aiohttp import ClientSession, WSMsgType
from foreground import Gate, load_detector

CACHE = modal_call.host.CACHE
FOLDER = CACHE / "interpret"


def recording(lang, seconds):
    labels = (
        Path(__file__)
        .with_name("interpret_samples.tsv")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    parts = []
    refs = []
    while True:
        i = len(parts) % len(labels)
        raw = modal_call.sample(f"interpret/{lang}-{i}.wav")
        x = np.frombuffer(raw, "<i2")
        voiced = np.flatnonzero(
            np.abs(x.astype(float)) > max(100, np.max(np.abs(x.astype(float))) * 0.025)
        )
        part = x[max(0, voiced[0] - 320) : voiced[-1] + 320].tobytes() + bytes(3840)
        if sum(map(len, parts)) >= seconds * 32000:
            break
        parts.append(part)
        refs.append(labels[i].split("\t"))
    return b"".join(parts), refs


def frames(pcm):
    for i in range(0, len(pcm) + 25600, 2560):
        yield pcm[i : i + 2560].ljust(2560, b"\0")


def bounds(pcm, pilot):
    gate = Gate(load_detector(), whole_turn=True)
    gate.continuous = pilot
    intervals = []
    for i, block in enumerate(frames(pcm), 1):
        for last, _, final in gate.feed(
            i, np.frombuffer(block, "<i2").astype("float32") / 32768
        ):
            if final:
                intervals.append((gate.onset, last))
    return intervals


async def replay(sender, listener, lang, seconds, pilot):
    pcm, refs = recording(lang, seconds)
    expected = bounds(pcm, pilot)
    duration = len(pcm) / 32000
    print(lang, round(duration, 2), expected, flush=True)
    label = f"{lang}-{seconds}-{'pilot' if pilot else 'whole'}"
    voice_codec.soundfile.write(
        FOLDER / f"{label}.input.wav", np.frombuffer(pcm, "<i2"), 16000
    )
    start = time.monotonic()

    async def feed():
        for i, block in enumerate(frames(pcm), 1):
            await asyncio.sleep(max(0, start + i * 0.08 - time.monotonic()))
            await sender.send_bytes(block)

    async def drain():
        async for _ in sender:
            pass

    tasks = [asyncio.create_task(feed()), asyncio.create_task(drain())]
    lines = []
    cursor = 0
    try:
        async with asyncio.timeout(duration + 70):
            while True:
                msg = await listener.receive()
                t = time.monotonic() - start
                if msg.type == WSMsgType.TEXT:
                    event = msg.json()
                    if event["type"] == "notice":
                        raise RuntimeError(event["text"])
                    if event["type"] == "line":
                        lines.append(dict(event, caption=t))
                        print(
                            "line",
                            round(t, 2),
                            event["onset"],
                            event["last"],
                            event["text"],
                            "→",
                            event["translation"],
                            flush=True,
                        )
                elif msg.type == WSMsgType.BINARY:
                    if msg.data[0] == 0:
                        continue
                    last = struct.unpack_from("<I", msg.data, 1)[0]
                    line = lines[-1]
                    assert line["last"] == last and "received" not in line
                    sound = voice_codec.decode_voice(msg.data[5:])
                    (FOLDER / f"{label}-{last}.wav").write_bytes(sound)
                    x = np.frombuffer(sound[44:], "<i2").astype(float)
                    active = np.flatnonzero(abs(x) > 200)
                    if len(active) <= 500:
                        raise RuntimeError("Silent section")
                    cursor = max(t, cursor)
                    line.update(
                        received=t,
                        audible=cursor + active[0] / 24000,
                        duration=len(x) / 24000,
                        peak=float(max(abs(x))),
                        rms=float(np.mean(x**2) ** 0.5),
                    )
                    cursor += len(x) / 24000
                    print("sound", round(t, 2), round(cursor, 2), flush=True)
                    if last == expected[-1][1]:
                        break
                else:
                    raise RuntimeError("Disconnected")
            await tasks[0]
        real = [i for line in lines for i in range(line["onset"], line["last"] + 1)]
        assert real == [i for a, b in expected for i in range(a, b + 1)]
        (FOLDER / f"{label}.json").write_text(
            json.dumps(
                {"lines": lines, "refs": refs, "duration": duration}, ensure_ascii=False
            ),
            encoding="utf8",
        )
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def check(seconds, modes):
    url = (CACHE / "mobile-url.txt").read_text().strip()
    code = (CACHE / "mobile-owner.txt").read_text().strip()
    async with ClientSession() as client:

        async def control(action):
            async with client.post(
                url + "/control/" + action,
                headers={"Authorization": "Bearer " + code},
                allow_redirects=False,
            ) as r:
                r.raise_for_status()
                return await r.json()

        if (await control("status"))["state"] != "off":
            raise RuntimeError("Existing room in use")
        try:
            state = await control("start")
            async with asyncio.timeout(265):
                while state["state"] == "starting":
                    await asyncio.sleep(3)
                    state = await control("status")
            assert state["state"] == "ready", state.get("problem")
            print("Ready", state["credit"], flush=True)
            for pilot in modes:
                seats = []
                for key, lang in zip(("owner", "guest"), ("en", "ml"), strict=True):
                    ws = await client.ws_connect(
                        url.replace("https:", "wss:") + "/call",
                        origin=url,
                        heartbeat=15,
                    )
                    await ws.send_json(
                        {
                            "token": state[key],
                            "lang": lang,
                            "consent": True,
                            "voice": True,
                            "cloud": "Modal",
                            "flac": True,
                            "interpret": pilot,
                        }
                    )
                    seats.append(ws)
                for ws in seats:
                    assert (await ws.receive_json(timeout=10))["type"] == "ready"
                    assert (await ws.receive_json(timeout=10)).get("interpret") == pilot
                for i, lang in enumerate(("en", "ml")):
                    if "--en" in sys.argv and i:
                        continue
                    await replay(seats[i], seats[1 - i], lang, seconds, pilot)
                for ws in seats:
                    await ws.close()
                await asyncio.sleep(1)
        finally:
            assert (await control("stop"))["state"] == "off"
            print("Room off", flush=True)


if __name__ == "__main__":
    seconds = int(sys.argv[1])
    if not 1 <= seconds <= 120:
        raise SystemExit("Choose 1 to 120 seconds")
    if "--zero-spend-verified" in sys.argv:
        asyncio.run(check(seconds, [True] if "--pilot" in sys.argv else [True, False]))
    else:
        for lang in ("en", "ml"):
            pcm, refs = recording(lang, seconds)
            print(
                lang, len(refs), len(pcm) / 32000, bounds(pcm, True), bounds(pcm, False)
            )
