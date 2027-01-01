"""Check both Swara seats using a synthetic line and its synthesized reply."""

import asyncio
import io
import re
import time
import wave

import host
import numpy as np
import voice_codec
from aiohttp import ClientSession, WSMsgType
from modal_call import sample


async def play(ws, pcm, times):
    for start in range(0, len(pcm) + 25600, 2560):
        times.append(time.monotonic())
        await ws.send_bytes(pcm[start : start + 2560].ljust(2560, b"\0"))
        await asyncio.sleep(0.08)


async def check(turns=False):
    async with ClientSession() as s:
        async with s.get(host.ADMIN) as resp:
            body = await resp.text()
            if "Modal · Voice ready" not in body:
                raise RuntimeError("Expected a dedicated Modal test room")
            links = re.findall('data-link="([^"]+)"', body)
        seats = []
        for link, lang in zip(links, ("en", "ml"), strict=True):
            origin, key = link.split("/#")
            ws = await s.ws_connect(
                origin.replace("https:", "wss:") + "/call", origin=origin
            )
            seats.append(ws)
            await ws.send_json(
                {
                    "token": key,
                    "lang": lang,
                    "cloud": "Modal",
                    "flac": turns,
                    "consent": True,
                    "voice": True,
                }
            )
            assert (await ws.receive_json(timeout=10))["type"] == "ready"
        for ws in seats:
            assert (await ws.receive_json(timeout=10))["type"] == "connected"
        if turns:
            await check_turns(*seats)
            for ws in seats:
                await ws.close()
            return
        pcm = sample()
        for a, b in (seats, seats[::-1]):
            times = []
            sender = asyncio.create_task(play(a, pcm, times))
            voices = []
            while True:
                try:
                    msg = await b.receive(timeout=5 if voices and sender.done() else 65)
                except TimeoutError:
                    if not voices:
                        raise
                    break
                if msg.type == WSMsgType.TEXT:
                    event = msg.json()
                    if event["type"] == "line" and not event.get("mine"):
                        sent = times[event["last"] - 1]
                        print(
                            "Frames",
                            event["onset"],
                            event["last"],
                            event["text"],
                            "→",
                            event["translation"],
                            round(time.monotonic() - sent, 2),
                            "s",
                        )
                    elif event["type"] == "notice":
                        raise RuntimeError(event["text"])
                elif msg.type == WSMsgType.BINARY:
                    if msg.data[0] == 0:
                        continue
                    with wave.open(io.BytesIO(msg.data[5:])) as wav:
                        data = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
                        assert wav.getframerate() == 24000 and data.std() > 10
                        print(
                            "Audible translated speech",
                            round(len(data) / 24000, 2),
                            "s. Received",
                            round(time.monotonic() - sent, 2),
                            "s after detected segment packet sent",
                        )
                        pcm = (
                            np.interp(
                                np.arange(0, len(data), 1.5), np.arange(len(data)), data
                            )
                            .astype("<i2")
                            .tobytes()
                        )
                    voices.append(pcm)
                else:
                    raise RuntimeError("Disconnected")
            await sender
            pcm = bytes(3200).join(voices)
        for ws in seats:
            await ws.close()


async def check_turns(a, b):
    offset = 0
    for name in ("dram", "vram", "long"):
        pcm = sample(f"probe-{name}.wav")
        times = []
        sender = asyncio.create_task(play(a, pcm, times))
        caption = None
        try:
            async with asyncio.timeout(80):
                while True:
                    msg = await b.receive()
                    if msg.type == WSMsgType.TEXT:
                        event = msg.json()
                        if event["type"] == "notice":
                            raise RuntimeError(event["text"])
                        if event["type"] == "line":
                            assert caption is None
                            caption = event
                            print(
                                name,
                                event["onset"],
                                event["last"],
                                event["text"],
                                "→",
                                event["translation"],
                            )
                    elif msg.type == WSMsgType.BINARY:
                        if msg.data[0] == 0:
                            continue
                        assert caption
                        wav = msg.data[5:]
                        if wav.startswith(b"fLaC"):
                            print("FLAC bytes", len(wav))
                            wav = voice_codec.decode_voice(wav)
                        with wave.open(io.BytesIO(wav)) as audio:
                            duration = audio.getnframes() / audio.getframerate()
                            assert (
                                np.frombuffer(
                                    audio.readframes(audio.getnframes()), "<i2"
                                ).std()
                                > 10
                            )
                        print(
                            name,
                            "seconds of speech",
                            round(duration, 2),
                            "received after",
                            round(
                                time.monotonic() - times[caption["last"] - offset - 1],
                                2,
                            ),
                        )
                        (host.CACHE / f"synth-{name}.wav").write_bytes(wav)
                        active = np.flatnonzero(np.abs(np.frombuffer(pcm, "<i2")) > 100)
                        assert caption["last"] - offset >= active[-1] // 1280
                        if name == "long":
                            assert "project" in caption["text"].lower() and duration > 8
                        else:
                            assert (
                                name.upper() in caption["text"]
                                and name.upper() in caption["translation"]
                            )
                        break
                    else:
                        raise RuntimeError("Disconnected")
        finally:
            await sender
        offset += len(times)


if __name__ == "__main__":
    asyncio.run(check())
