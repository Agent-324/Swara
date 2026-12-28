"""Local bridge for a single two-person demo. No generic proxy or file server."""

import asyncio
import json
import struct
import time
from collections import deque

import numpy as np
from aiohttp import ClientError, ClientTimeout, WSMsgType

ORIGIN = "http://127.0.0.1:8765"
LANGS = ("en", "ml", "ta", "hi")


async def post(session, endpoint, body, timeout=12):
    async with session.post(
        ORIGIN + endpoint,
        data=body,
        headers={"Origin": ORIGIN, "Content-Type": "application/octet-stream"},
        timeout=ClientTimeout(total=timeout),
    ) as response:
        response.raise_for_status()
        return await response.read()


async def classify(session, source, text, samples):
    if source == "en" or not samples:
        return text
    try:
        body = await post(session, "/local-review/" + source, samples, 5)
        return json.loads(body)["text"].strip() or text
    except (ClientError, OSError, ValueError, KeyError, TimeoutError):
        return text


class Participant:
    def __init__(self, ws, lang, voice):
        self.ws, self.lang, self.voice = ws, lang, voice
        self.frames = deque(maxlen=400)
        self.number = 0
        self.turns = asyncio.Queue(maxsize=3)
        self.speech = asyncio.Queue(maxsize=3)
        self.previous = None
        self.updated = 0
        self.peer = None
        self.ready = False

    def phrase(self, onset, last):
        if not onset or last < onset or last - onset >= 375:
            return b""
        parts = [x for i, x in self.frames if onset <= i <= last]
        return b"".join(parts) if len(parts) == last - onset + 1 else b""

    async def send_audio(self, asr):
        # 80 ms of mono 16 kHz PCM per message, with a small jitter allowance.
        credit = 20
        stamp = time.monotonic()
        async for msg in self.ws:
            if msg.type != WSMsgType.BINARY or len(msg.data) != 2560:
                break
            if not self.peer:
                continue
            now = time.monotonic()
            credit = min(25, credit + (now - stamp) * 13) - 1
            stamp = now
            if credit < 0:
                break
            self.number += 1
            pcm = (np.frombuffer(msg.data, dtype="<i2").astype("<f4") / 32768).tobytes()
            self.frames.append((self.number, pcm))
            await asr.send_bytes(b"\x00" + pcm)
            # Original sound is always available, independently of delayed TTS.
            await self.peer.ws.send_bytes(b"\x00" + msg.data)

    async def captions(self, asr):
        async for msg in asr:
            if msg.type != WSMsgType.TEXT:
                return
            result = json.loads(msg.data)
            text = result.get("text", "").strip()
            if not text or not self.peer:
                continue
            if not result.get("final"):
                await self.peer.ws.send_json({"type": "draft", "text": text})
                continue
            samples = self.phrase(result.get("onset"), result.get("last"))
            if self.turns.full():
                await self.peer.ws.send_json(
                    {"type": "notice", "text": "Catching up. Pause between sentences."}
                )
            # Apply backpressure instead of throwing away an entire phrase.
            await self.turns.put(
                (text, samples, result.get("onset"), result.get("last"))
            )

    async def translate(self, session):
        while True:
            draft, samples, onset, last = await self.turns.get()
            peer = self.peer
            text = await classify(session, self.lang, draft, samples)
            body = {"text": text, "target": peer.lang}
            if self.previous and time.monotonic() - self.updated < 30:
                body["previous"] = self.previous
            try:
                async with session.post(
                    ORIGIN + "/translate",
                    json=body,
                    headers={"Origin": ORIGIN},
                    timeout=ClientTimeout(total=12),
                ) as resp:
                    resp.raise_for_status()
                    translation = (await resp.json())["translation"]
            except (ClientError, OSError, ValueError, KeyError, TimeoutError):
                await peer.ws.send_json(
                    {
                        "type": "line",
                        "text": text,
                        "translation": "Translation unavailable",
                    }
                )
                continue
            self.previous = {
                "text": text,
                "target": peer.lang,
                "translation": translation,
            }
            self.updated = time.monotonic()
            line = {"type": "line", "onset": onset, "last": last, **self.previous}
            await peer.ws.send_json(line)
            await self.ws.send_json({**line, "mine": True})
            if peer.voice and self.voice:
                await self.speech.put((last, self.previous, samples))

    async def synthesize(self, session, lock):
        # Keep the single DhVaani worker ordered, but release translation
        # immediately so the next caption never waits on the previous WAV.
        while True:
            last, turn, samples = await self.speech.get()
            peer = self.peer
            try:
                if not last or not 3200 * 4 <= len(samples) <= 16000 * 4 * 10:
                    raise ValueError("Reference duration")
                packet = (
                    json.dumps(turn, ensure_ascii=False).encode()
                    + b"\n"
                    + samples
                )
                async with lock:
                    wav = await post(session, "/speak", packet, 15)
                # Match the caption even if the next turn is already visible.
                await peer.ws.send_bytes(struct.pack("<BI", 1, last) + wav)
            except (ClientError, OSError, ValueError, KeyError, TimeoutError):
                await peer.ws.send_json(
                    {
                        "type": "notice",
                        "text": "Voice skipped. Use short phrases or listen to the original.",
                    }
                )

    async def run(self, session, lock, pair):
        async with session.ws_connect(
            "http://127.0.0.1:8766/filtered/" + self.lang, origin=ORIGIN, compress=0
        ) as asr:
            tasks = [
                asyncio.create_task(fn)
                for fn in (
                    self.send_audio(asr),
                    self.captions(asr),
                    self.translate(session),
                    self.synthesize(session, lock),
                )
            ]
            try:
                await self.ws.send_json({"type": "ready"})
                await pair(self)
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
