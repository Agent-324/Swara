"""Cloud tests on the checked-in synthetic Swara prompts only. No caller audio."""

import argparse
import asyncio
import base64
import csv
import getpass
import hashlib
import json
import os
import time
import wave
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / ".asr-panel/cloud"

with (BASE / "translation/calls.tsv").open(encoding="utf-8-sig") as f:
    CASES = list(csv.DictReader(f, delimiter="\t"))
LANG = {"ml": "Malayalam", "hi": "Hindi", "ta": "Tamil", "en": "English"}
AUDIO_IDS = (2, 5, 10, 3, 7, 9)
URL = "https://generativelanguage.googleapis.com/v1beta/models/"


def generate(key, model, parts, config):
    data = json.dumps(
        {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
    ).encode()
    request = Request(
        URL + model + ":generateContent",
        data,
        {"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urlopen(request, timeout=45) as resp:
        payload = json.load(resp)
    return [
        p for p in payload["candidates"][0]["content"]["parts"] if not p.get("thought")
    ]


def synth(key, model, i):
    row = CASES[i - 1]
    voice = "Kore" if i in AUDIO_IDS[:3] else "Puck"
    line = (
        f"Read aloud exactly this conversational {LANG[row['source']]} and English code-mixed sentence with a natural Indian accent: "
        + row["current"]
    )
    parts = generate(
        key,
        model,
        [{"text": line}],
        {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
    )
    audio = parts[0]["inlineData"]
    if "rate=24000" not in audio["mimeType"]:
        raise ValueError("Sample rate")
    raw = np.frombuffer(base64.b64decode(audio["data"]), "<i2").astype("f")
    # 24 to 16 kHz. Low pass before resampling.
    j = np.arange(-32, 33)
    h = np.sinc(j * 0.62) * np.hamming(65)
    filtered = np.convolve(raw, h / h.sum(), "same")
    pcm = (
        np.interp(np.arange(0, len(raw), 1.5), np.arange(len(raw)), filtered)
        .clip(-32768, 32767)
        .astype("<i2")
    )
    path = OUT / f"synthetic-{i}.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(pcm.tobytes())
    return {
        "seconds": round(len(pcm) / 16000, 2),
        "voice": voice,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def fixture(i):
    """Refuse to send unregistered WAVs or an accidentally replaced fixture."""
    if i not in AUDIO_IDS:
        raise ValueError("Unknown clip")
    path = OUT / f"synthetic-{i}.wav"
    ledger = OUT / f"tts-{TTS}.jsonl"
    hashes = {
        r["id"]: r.get("sha256")
        for r in map(json.loads, ledger.read_text(encoding="utf8").splitlines())
    }
    if hashes.get(i) != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Unexpected audio file")
    return path


def phrase(row, context):
    prev = row["previous"] if context else ""
    return (
        f"Translate the current call turn from {LANG[row['source']]} (possibly mixed with English or written in Roman letters) into {LANG[row['target']]}. "
        "Preserve names, numbers, tense and negation. Output only the current turn's translation. "
        f"Previous turn for context: {prev}\nCurrent turn: {row['current']}"
    )


def run(key, kind, model, ids):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{kind}-{model}.jsonl"
    done = (
        {
            (v["id"], v["context"])
            for v in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    for i in ids:
        row = CASES[i - 1]
        for ctx in [False, True] if row["previous"] and kind == "mt" else [False]:
            if (i, ctx) in done:
                continue
            start = time.perf_counter()
            try:
                if kind == "tts":
                    result = synth(key, model, i)
                elif kind == "mt":
                    parts = generate(
                        key, model, [{"text": phrase(row, ctx)}], {"temperature": 0}
                    )
                    result = {
                        "output": "".join(p.get("text", "") for p in parts).strip()
                    }
                else:
                    result = recognize(key, kind, model, i, row)
                result.update(
                    id=i, context=ctx, ms=round((time.perf_counter() - start) * 1000)
                )
                if not result.get("output", "ok"):
                    raise ValueError("No output")
                with path.open("a") as f:
                    print(json.dumps(result), file=f)
                print(model, i, result["ms"], flush=True)
            except HTTPError as e:
                print(model, i, "HTTP", e.code, flush=True)
                return False
            except Exception as e:  # noqa: BLE001 - hide error details that may contain keys
                print(
                    model,
                    i,
                    type(e).__name__,
                    getattr(getattr(e, "rcvd", None), "code", None),
                    flush=True,
                )
                return False

    return True


def recognize(key, kind, model, i, row):
    path = fixture(i)
    if kind == "interpret":
        return asyncio.run(interpret(key, model, path))
    if kind.startswith("live"):
        from compare_cloud import replay
        from compare_streams import audio, metrics

        x = audio(path)
        events, codes = asyncio.run(
            replay(x, model, row["source"] if kind == "live-pair" else "india", key)
        )
        m = metrics(events, row["current"], len(x) / 16000)
        return {
            "output": m["text"],
            "first": m["first_ms"],
            "tail": m["tail_ms"],
            "codes": codes,
        }
    audio_part = {
        "inlineData": {
            "mimeType": "audio/wav",
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        }
    }
    if kind == "asr":
        from gemini_asr import language_hints

        config = {
            "audioTranscriptionConfig": {
                "mode": "VERBATIM",
                "languageCodes": language_hints("india"),
            }
        }
        parts = generate(key, model, [audio_part], config)
    else:
        prompt = "Transcribe verbatim. Use native script for Malayalam, Tamil, Hindi. Write English words using Latin script, numbers in digits. Output only the transcript."
        if kind == "speech-en":
            prompt = "Translate the mixed-language speech into English. Preserve negation and numbers. Output only the translation."
        parts = generate(key, model, [{"text": prompt}, audio_part], {"temperature": 0})
    text = " ".join(
        p.get("text") or p.get("audioTranscription", {}).get("text", "") for p in parts
    )
    return {"output": text.strip()}


async def interpret(key, model, path):
    from websockets.asyncio.client import connect

    from gemini_live import URL

    cfg = {
        "model": "models/" + model,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "translationConfig": {
                "targetLanguageCode": "en",
                "echoTargetLanguage": False,
            },
        },
        "realtimeInputConfig": {"activityHandling": "NO_INTERRUPTION"},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    }
    with wave.open(str(path), "rb") as w:
        pcm = w.readframes(w.getnframes())
    duration = len(pcm) / 32
    pcm += bytes(32000)
    audio_first = None
    inp = []
    out = []
    async with connect(
        URL,
        additional_headers={"x-goog-api-key": key},
        open_timeout=12,
        close_timeout=1,
        compression=None,
    ) as ws:
        await ws.send(json.dumps({"setup": cfg}))
        if "setupComplete" not in json.loads(await asyncio.wait_for(ws.recv(), 12)):
            raise ValueError("Setup failed")
        start = time.perf_counter()

        async def receive():
            nonlocal audio_first
            async for msg in ws:
                data = json.loads(msg).get("serverContent", {})
                for p in data.get("modelTurn", {}).get("parts", []):
                    if p.get("inlineData") and audio_first is None:
                        audio_first = round((time.perf_counter() - start) * 1000)
                for k, b in [("inputTranscription", inp), ("outputTranscription", out)]:
                    if data.get(k, {}).get("text"):
                        b.append(data[k]["text"])
                if out and data.get("turnComplete"):
                    return True
            return False

        task = asyncio.create_task(receive())
        try:
            for j in range(0, len(pcm), 1280):
                await asyncio.sleep(
                    max(
                        0, start + min(j + 1280, len(pcm)) / 32000 - time.perf_counter()
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "realtimeInput": {
                                "audio": {
                                    "mimeType": "audio/pcm;rate=16000",
                                    "data": base64.b64encode(
                                        pcm[j : j + 1280]
                                    ).decode(),
                                }
                            }
                        }
                    )
                )
            await ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
            try:
                complete = await asyncio.wait_for(task, 6)
            except TimeoutError:
                print("Timed out", len(inp), len(out), audio_first, flush=True)
                if not out:
                    raise
                complete = False
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return {
        "output": "".join(out),
        "input": "".join(inp),
        "audio_first": audio_first,
        "duration": duration,
        "partial": not complete,
    }


TTS = "gemini-2.5-flash-preview-tts"
STREAMS = ("gemini-transcribe-live-1", "gemini-3.5-transcribe-live")
LITE = "gemini-3.5-flash-lite"
TASKS = {
    "tts": (TTS,),
    "live": STREAMS,
    "live-pair": STREAMS,
    "asr": ("gemini-transcribe-1", "gemini-3.5-transcribe"),
    "mt": (LITE, "gemini-2.5-flash", "gemini-3.8-flash", "gemma-4-31b-it"),
    "interpret": ("gemini-4-live-translate", "gemini-3.5-live-translate-preview"),
    "prompt": (LITE,),
    "speech-en": (LITE,),
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__ + " Google API quotas and costs apply."
    )
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--model", help="Defaults to first model for this task")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use all 6 clips or 30 written cases. Default is a smoke test.",
    )
    args = parser.parse_args()
    models = TASKS[args.task]
    model = args.model or models[0]
    if model not in models:
        parser.error("Choose from " + ", ".join(models))
    if args.task == "mt":
        ids = [5, 4, 25, 2, 10] + (
            [i for i in range(1, 31) if i not in (5, 4, 25, 2, 10)] if args.full else []
        )
    else:
        ids = AUDIO_IDS if args.full else AUDIO_IDS[:3]
    key = os.environ.get("GEMINI_API_KEY") or getpass.getpass("Google Gemini API key: ")
    if not key or not run(key, args.task, model, ids):
        raise SystemExit(1)
