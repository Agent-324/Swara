"""Local CPU call and user-initiated, single-turn notebook review."""

import asyncio
import base64
import io
import re
import secrets
import time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from bridge import Participant

import shruti_review
from speech_gate import Gate, load_detector
from translation.local import Indic

ROOT = Path(__file__).resolve().parents[1]
_codes = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float32)
LEVELS = np.sign(_codes) * (256.0 ** (np.abs(_codes) / 127) - 1) / 255
QUIET = np.zeros(1280, dtype=np.float32)


def decode_phrase(blob):
    """Accept one bounded WebM Opus clip recorded in the mobile browser."""
    import av

    with av.open(io.BytesIO(blob), format="webm", mode="r") as src:
        if (
            len(src.streams) != 1
            or src.streams[0].type != "audio"
            or src.streams[0].codec_context.name not in ("opus", "libopus")
        ):
            raise ValueError("Expected Opus")
        resample = av.AudioResampler(format="flt", layout="mono", rate=16000)
        parts = []
        count = 0
        for frame in src.decode(audio=0):
            for mono in resample.resample(frame):
                count += mono.samples
                if count > 160000:
                    raise ValueError("Phrase too long")
                parts.append(mono.to_ndarray().ravel())
        if count < 3200:
            raise ValueError("Phrase too short")
        return np.concatenate(parts)


class Classroom:
    def __init__(self):
        from faster_whisper import WhisperModel

        self.detector = load_detector()
        if self.detector is None:
            raise RuntimeError("Missing the Silero detector in .venv")
        self.whisper = WhisperModel(
            str(ROOT / "model"),
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=True,
        )
        shruti_review.configure_server([])
        for code in ("ml", "ta", "hi"):
            shruti_review.load(code)
        self.mt = Indic("cpu", beam=1)
        self.key = secrets.token_urlsafe(32)
        self.latest = self.expiry = None

    def caller(self, ws, lang, review):
        return Caller(self, ws, lang, review)

    def panel(self, url):
        if not url.startswith("https://"):
            return "<p>Local test only. Run project-hour.cmd without --local for phone invites.</p>"
        link = ROOT / ".asr-panel/review-notebook.txt"
        ident = link.read_text().strip() if link.exists() else ""
        notebook = (
            "https://colab.research.google.com/drive/" + ident
            if re.fullmatch(r"[\w-]{20,80}", ident)
            else "https://colab.research.google.com/"
        )
        payload = "caption" if url.endswith(".lhr.life") else "audio and caption"
        return f"""<details id="review"><summary>Optional · Review one turn in Colab</summary>
        <p>Both callers must allow review before joining. The notebook can read the latest
        {payload} for 60 seconds. Keep the host code private.</p>
        <a href="{notebook}" target="_blank" rel="noreferrer">Open review notebook</a>
        <button data-link="{url}#{self.key}">Copy host code</button>
        <p>Run setup on a free T4, then paste the code into cell 2. After a caption appears,
        run cell 3 once for the latest turn. End this session before changing partners.</p></details>"""

    def infer(self, samples, source, target):
        if source == "en":
            pieces, _ = self.whisper.transcribe(
                samples,
                language="en",
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            text = "".join(p.text for p in pieces).strip()
        else:
            text = shruti_review.recognize(samples, source)
        if not text:
            return None
        translated = (
            text if source == target else self.mt.translate(text, source, target)
        )
        if not translated.strip():
            raise ValueError("Empty translation")
        return text, translated

    def clear(self):
        if self.expiry:
            self.expiry.cancel()
        self.expiry = self.latest = None

    def offer(self, caller, line, samples):
        if (
            not (caller.review and caller.peer.review)
            or caller.lang == caller.peer.lang
        ):
            return
        self.clear()
        self.latest = (
            secrets.token_urlsafe(18),
            caller,
            line,
            None if caller.tap else samples,
        )
        self.expiry = asyncio.get_running_loop().call_later(60, self.clear)

    async def review(self, request):
        # Only the loopback dashboard has this capability. Phone invites cannot read turns.
        header = request.headers.get("Authorization", "")
        if not header.isascii() or not secrets.compare_digest(
            header, "Bearer " + self.key
        ):
            raise web.HTTPForbidden()
        if request.content_type != "application/json":
            raise web.HTTPBadRequest()
        try:
            data = await request.json()
        except (ValueError, RecursionError):
            raise web.HTTPBadRequest() from None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest()
        if not self.latest:
            raise web.HTTPConflict()
        uid, caller, line, samples = self.latest
        if caller.ws.closed or caller.peer.ws.closed:
            raise web.HTTPConflict()
        if data == {"action": "read"}:
            pcm = (
                (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
                if samples is not None
                else b""
            )
            return web.json_response(
                {
                    "id": uid,
                    "source": caller.lang,
                    "target": caller.peer.lang,
                    "text": line["text"],
                    "translation": line["translation"],
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
        if data.get("action") != "publish" or uid != data.get("id"):
            raise web.HTTPConflict()
        if not all(
            isinstance(data.get(k), str) and 0 < len(data[k].strip()) <= 512
            for k in ("text", "translation")
        ):
            raise web.HTTPBadRequest()
        self.clear()
        await caller.deliver(
            {
                **line,
                "type": "review",
                "text": data["text"],
                "translation": data["translation"],
            }
        )
        return web.json_response({"sent": True})


class Caller(Participant):
    def __init__(self, engine, ws, lang, review):
        super().__init__(ws, lang, False)
        self.engine = engine
        self.review = review
        self.tap = False
        self.recordings = {}
        self.gate = Gate(engine.detector, live_call=True)

    async def receive(self):
        credit, stamp = (100 if self.tap else 20), time.monotonic()
        pieces = []
        async for msg in self.ws:
            if self.tap:
                if msg.type != WSMsgType.BINARY or not 32 <= len(msg.data) <= 128001:
                    return
                if not self.peer:
                    continue
                opus = msg.data[0] == 2
                payload = msg.data[1:]
                if not opus and (len(payload) < 3840 or len(payload) % 1280):
                    return
                now = time.monotonic()
                credit = min(150, credit + (now - stamp) * 13) - 8
                stamp = now
                if credit < 0:
                    return
                try:
                    samples = (
                        await asyncio.to_thread(decode_phrase, payload)
                        if opus
                        else LEVELS[np.frombuffer(payload, dtype=np.uint8)]
                    )
                except (ValueError, OSError, RuntimeError):
                    await self.ws.send_json(
                        {
                            "type": "notice",
                            "text": "Audio could not be read. Please repeat.",
                        }
                    )
                    continue
                credit -= max(0, len(samples) // 1280 - 8)
                self.number += 1
                self.recordings[self.number] = msg.data
                await self.turns.put((self.number, samples))
                continue
            if msg.type != WSMsgType.BINARY or len(msg.data) not in (1, 1280):
                return
            if not self.peer:
                continue
            now = time.monotonic()
            credit = min(25, credit + (now - stamp) * 13) - 1
            stamp = now
            if credit < 0:
                return
            self.number += 1
            pcm = QUIET
            if len(msg.data) == 1280:
                await self.peer.ws.send_bytes(b"\0" + msg.data)
                pcm = LEVELS[np.frombuffer(msg.data, dtype=np.uint8)]
            for _, audio, final in self.gate.feed(self.number, pcm):
                pieces.append(audio)
                if final:
                    if self.turns.full():
                        await self.ws.send_json(
                            {
                                "type": "notice",
                                "text": "Captions behind. Pause a moment.",
                            }
                        )
                    await self.turns.put((self.number, np.concatenate(pieces)))
                    pieces.clear()

    async def deliver(self, line):
        await self.peer.ws.send_json(line)
        await self.ws.send_json({**line, "mine": True})

    async def captions_cpu(self, lock):
        while True:
            number, audio = await self.turns.get()
            recording = self.recordings.pop(number, None)
            async with lock:
                try:
                    result = await asyncio.to_thread(
                        self.engine.infer, audio, self.lang, self.peer.lang
                    )
                except (RuntimeError, ValueError, OSError, IndexError, KeyError) as exc:
                    print("CPU inference failed:", type(exc).__name__)
                    await self.ws.send_json(
                        {"type": "notice", "text": "Please repeat in a shorter phrase."}
                    )
                    continue
                if not result:
                    continue
                line = {
                    "type": "line",
                    "last": number,
                    "target": self.peer.lang,
                    "text": result[0],
                    "translation": result[1],
                }
                self.engine.offer(self, line, audio)
                await self.deliver(line)
                if recording:
                    await self.peer.ws.send_bytes(recording)

    async def run(self, session, lock, pair):
        await self.ws.send_json({"type": "ready"})
        await pair(self)
        tasks = [
            asyncio.create_task(self.receive()),
            asyncio.create_task(self.captions_cpu(lock)),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
