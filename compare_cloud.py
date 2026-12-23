"""Send a consented test panel to Gemini Live at real-time speed. May incur charges."""
import argparse
import asyncio
import base64
import csv
import getpass
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from compare_streams import audio, metrics
from gemini_live import URL, setup


async def replay(signal, model, language, key):
    request = setup(language)
    request["setup"]["model"] = "models/" + model
    events, finals, codes = [], [], []
    async with connect(URL, additional_headers={"x-goog-api-key": key},
                       open_timeout=10, close_timeout=1, compression=None) as remote:
        await remote.send(json.dumps(request))
        if "setupComplete" not in json.loads(await asyncio.wait_for(remote.recv(), 10)):
            raise ValueError("Setup rejected")

        async def receive():
            async for message in remote:
                payload = json.loads(message)
                if "error" in payload:
                    raise ValueError("Transcription failed")
                content = payload.get("serverContent", {})
                for field in ("interimInputTranscription", "inputTranscription"):
                    item = content.get(field, {})
                    text = (item.get("text") or "").strip()
                    if not text:
                        continue
                    events.append((perf_counter() - start, " ".join(finals + [text])))
                    if field == "inputTranscription":
                        finals.append(text)
                        codes.append(item.get("languageCodes") or item.get("languageCode"))
                if content.get("turnComplete") and ended and finals and events[-1][1] == " ".join(finals):
                    return

        data = np.pad(signal, (0, -len(signal) % 640 + 5120))
        start = perf_counter()
        ended = False
        task = asyncio.create_task(receive())
        try:
            for i in range(0, len(data), 640):
                await asyncio.sleep(max(0, start + (i+640)/16000 - perf_counter()))
                pcm = (data[i:i+640]*32768).astype("<i2").tobytes()
                await remote.send(json.dumps({"realtimeInput":{"audio":{
                    "mimeType":"audio/pcm;rate=16000","data":base64.b64encode(pcm).decode()}}}))
            ended = True
            await remote.send(json.dumps({"realtimeInput":{"audioStreamEnd":True}}))
            try:
                await asyncio.wait_for(task, 3)
            except asyncio.TimeoutError:
                pass
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    if not events or events[-1][1] != " ".join(finals):
        raise MissingCaption("Missing completed caption")
    return events, codes


class MissingCaption(ValueError):
    pass


async def evaluate(args, model, key):
    with args.manifest.open(encoding="utf-8-sig") as src:
        for name, lang, ref in csv.reader(src, delimiter="\t"):
            x = audio(args.manifest.parent/name)
            try:
                events, codes = await replay(x, model, lang if args.pair else "india", key)
            except (ConnectionClosed, OSError, ValueError) as exc:
                print(json.dumps(dict(engine=model, file=name, error=type(exc).__name__,
                                      code=getattr(exc, "code", None))), flush=True)
                if isinstance(exc, MissingCaption):
                    continue
                return
            print(json.dumps(dict(file=name, engine=model, language=lang, codes=codes,
                                  sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                                  **metrics(events, ref, len(x)/16000)),ensure_ascii=False),flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["gemini-transcribe-live-1",
                        "gemini-3.5-transcribe-live"], required=True)
    args = parser.parse_args()
    key = os.environ.get("GEMINI_API_KEY") or getpass.getpass("Gemini key: ")
    await asyncio.gather(*(evaluate(args, model, key) for model in args.models))


if __name__ == "__main__":
    asyncio.run(main())
