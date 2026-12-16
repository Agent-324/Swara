"""Replay local clips in 80 ms frames. Manifest rows are file, language, transcript (TSV)."""
import argparse
import base64
import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep
import unicodedata

import av
import numpy as np


def read_clip(path):
    with av.open(str(path)) as audio:
        converter = av.AudioResampler(format="flt", layout="mono", rate=16000)
        frames = [item.to_ndarray().ravel() for frame in audio.decode(audio=0)
                  for item in converter.resample(frame)]
        frames.extend(item.to_ndarray().ravel() for item in converter.resample(None))
    return np.concatenate(frames)


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFC", text.casefold())
                   if unicodedata.category(c)[0] in "LMN")


def words(text):
    return [token for part in text.split() if (token := normalize(part))]


def score(reference, result):
    gold = normalize(reference)
    if gold:
        tokens = words(reference)
        result.update(edits=errors(gold, normalize(result["text"])), characters=len(gold),
                      word_edits=errors(tokens, words(result["text"])), words=len(tokens))


def summary(results):
    totals = {key: sum(row.get(key, 0) for row in results)
              for key in ("words", "word_edits", "characters", "edits")}
    for metric, numerator, denominator in (("wer", "word_edits", "words"), ("cer", "edits", "characters")):
        if totals[denominator]:
            totals[metric] = round(totals[numerator] / totals[denominator], 4)
    totals["clips"] = len(results)
    totals["empty"] = sum(not row["text"].strip() for row in results)
    phrases = [p for row in results for p in row.get("phrases", [])]
    totals["phrases"] = len(phrases)
    for key in ("first_ms", "tail_ms"):
        times = [p[key] for p in phrases if p.get(key) is not None]
        if times:
            for q in (50, 95):
                totals[f"p{q}_{key}"] = round(float(np.percentile(times, q)))
    return totals


def errors(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference):
        row = [i + 1]
        for j, actual in enumerate(hypothesis):
            row.append(min(row[j] + 1, previous[j + 1] + 1, previous[j] + (expected != actual)))
        previous = row
    return previous[-1]


def replay(model, audio, language, chunk):
    from gama_stream import Stream
    stream = Stream(model, language, chunk)
    original = len(audio)
    audio = np.pad(audio, (0, (-original) % 1280 + 5120))
    first = None
    elapsed = 0
    finished = 0
    for start in range(0, len(audio), 1280):
        end = min(start + 1280, len(audio))
        before = perf_counter()
        if chunk == 1 and model.device == "cuda":
            text = stream.live_frame(audio[start:end], final=end == len(audio))
        else:
            text = stream.push(audio[start:end], final=end == len(audio))
            if end == len(audio):
                text = stream.finish()
        duration = perf_counter() - before
        elapsed += duration
        finished = max(finished, end / 16000) + duration
        if first is None and text:
            first = round(finished * 1000)
    return dict(text=text, first_ms=first, compute_ratio=round(elapsed * 16000 / len(audio), 3),
                tail_ms=round((finished - original / 16000) * 1000))


def live_replay(audio, language):
    """Replay the worklet's packets in real time and measure replies on localhost."""
    from websockets.sync.client import connect
    from threading import Thread
    helper = Path(__file__).with_name("replay-capture.cjs")
    raw = subprocess.check_output(["node", str(helper)], input=audio.astype("<f4").tobytes())
    packets = [json.loads(line) for line in raw.splitlines()]
    phrases, first = [], None
    with connect("ws://127.0.0.1:8766/listen/" + language,
                 origin="http://127.0.0.1:8765", compression=None) as ws:
        def send():
            for packet in packets:
                sleep(max(0, start + packet["sent"] - perf_counter()))
                flags = int(packet["final"]) | (2 if packet.get("quiet") else 0)
                ws.send(bytes([flags]) + base64.b64decode(packet["data"]))
            ws.send("drain")

        start = perf_counter()
        sender = Thread(target=send, daemon=True)
        sender.start()
        while True:
            event = json.loads(ws.recv(timeout=30 + len(audio) / 16000))
            now = perf_counter() - start
            if event.get("drained"):
                break
            timing = packets[event["frame"] - 1]
            text = event["text"]
            if text and first is None:
                first = dict(first_text=text, first_ms=round(1000 * (now - timing["onset"])))
            if event["final"]:
                if first:
                    phrases.append(dict(**first, text=text, verified=event.get("verified", False),
                                        tail_ms=round(1000 * (now - timing["lastVoice"])),
                                        prefix_kept=normalize(text).startswith(normalize(first["first_text"]))))
                first = None
        sender.join()
    return dict(text=" ".join(p["text"] for p in phrases), phrases=phrases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--chunk", type=int, choices=[1, 4, 7, 14], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--live", action="store_true", help="Use the running local service and Node worklet replay")
    parser.add_argument("--summary", action="store_true", help="Write aggregate error rates and timings to stderr")
    args = parser.parse_args()
    if not args.live:
        from gama_stream import Gama
        model = Gama(args.device)
        if args.device == "cuda" and args.chunk == 1:
            model.prepare_graph()
        replay(model, np.zeros(16000, dtype=np.float32), "auto", args.chunk)
    results = []
    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        for filename, language, reference in csv.reader(source, delimiter="\t"):
            signal = read_clip(args.manifest.parent / filename)
            result = live_replay(signal, language) if args.live else replay(model, signal, language, args.chunk)
            score(reference, result)
            results.append(result)
            print(json.dumps(dict(file=filename, language=language, **result), ensure_ascii=False),
                  flush=True)
    if args.summary:
        print(json.dumps(summary(results)), file=sys.stderr)
