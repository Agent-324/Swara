"""Loopback relay for Gemini Transcribe Live 1. Credentials stay on the server."""
import asyncio
import base64
import json
import threading

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, WebSocketException

from gemini_asr import _LANGUAGES, language_hints


URL = ("wss://generativelanguage.googleapis.com/ws/"
       "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")


def setup(language):
    return {"setup": {
        "model": "models/gemini-transcribe-live-1",
        "generationConfig": {"responseModalities": ["TEXT"]},
        "inputAudioTranscription": {
            "languageCodes": language_hints(language),
        },
        "realtimeInputConfig": {"automaticActivityDetection": {
            "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH",
            "endOfSpeechSensitivity": "END_SENSITIVITY_HIGH",
            "silenceDurationMs": 250,
            "prefixPaddingMs": 80,
        }},
    }}


async def upload(browser, remote):
    async for packet in browser:
        if packet == "drain":
            await remote.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            return True
        if not isinstance(packet, bytes) or len(packet) != 1280:
            await browser.close(1003, "Expected 40 ms of PCM16")
            return False
        await remote.send(json.dumps({"realtimeInput": {"audio": {
            "mimeType": "audio/pcm;rate=16000",
            "data": base64.b64encode(packet).decode("ascii"),
        }}}))
    return False


async def download(browser, remote, finished):
    async for raw in remote:
        message = json.loads(raw)
        if "error" in message:
            raise ValueError("Cloud transcription error")
        content = message.get("serverContent", {})
        for field in ("interimInputTranscription", "inputTranscription"):
            text = content.get(field, {}).get("text", "").strip()
            if text:
                final = field == "inputTranscription"
                item = content[field]
                await browser.send(json.dumps({"text": text, "final": final,
                    "language": item.get("languageCode") or item.get("languageCodes")}))
                if final:
                    finished.set()
        if content.get("turnComplete"):
            finished.set()


async def relay(browser, api_key):
    language = browser.request.path.removeprefix("/live/")
    if language not in ("auto", "india", *_LANGUAGES):
        await browser.close(1008, "Unknown language")
        return
    try:
        async with connect(URL, additional_headers={"x-goog-api-key": api_key},
                           open_timeout=10, close_timeout=1, compression=None) as remote:
            await remote.send(json.dumps(setup(language)))
            if "setupComplete" not in json.loads(await asyncio.wait_for(remote.recv(), 12)):
                raise ValueError("Live setup failed")
            await browser.send('{"ready":true}')
            finished = asyncio.Event()
            sender = asyncio.create_task(upload(browser, remote))
            receiver = asyncio.create_task(download(browser, remote, finished))
            try:
                await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                if receiver.done():
                    receiver.result()
                    raise ValueError("Live session closed")
                if sender.result():
                    finished.clear()
                    try:
                        await asyncio.wait_for(finished.wait(), 2.5)
                    except TimeoutError:
                        pass
                    if receiver.done():
                        receiver.result()
                    await browser.send('{"drained":true}')
            finally:
                sender.cancel()
                receiver.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)
    except (OSError, WebSocketException, ValueError):
        await browser.close(1011, "Gemini Live disconnected. Check your connection, key and quota.")


async def run(api_key, ready):
    async with serve(lambda ws: relay(ws, api_key), "127.0.0.1", 8767,
                     origins=["http://127.0.0.1:8765", "http://localhost:8765"],
                     compression=None, max_size=1280, max_queue=32):
        ready.set()
        await asyncio.Future()


def start(api_key):
    ready = threading.Event()
    threading.Thread(target=asyncio.run, args=(run(api_key, ready),), daemon=True).start()
    return ready
