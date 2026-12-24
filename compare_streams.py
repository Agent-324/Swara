"""Replay 16 kHz mono WAVs at call speed through Gama or local SraVaani Live."""
import argparse
import csv
import hashlib
import json
import re
import sys
import wave
from collections import Counter
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import numpy as np

from benchmark import normalize, score, words
from sravaani_live import DRAFT_RIGHT, LocalSraVaani


def audio(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Expected mono 16 kHz PCM16")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f") / 32768


def packets(signal, start):
    # Finish a partial packet and allow four silent frames for endpointing.
    padded = np.pad(signal, (0, (-len(signal)) % 1280 + 5120))
    for i in range(0, len(padded), 1280):
        sleep(max(0, start + (i+1280)/16000 - perf_counter()))
        yield padded[i:i+1280], i >= len(signal), i+1280 == len(padded)


def gama(signal, language, hybrid=False, sources=None, metadata=None, smart=False, primary=False):
    from websockets.sync.client import connect
    events = []
    route = "/hybrid/listen/" if hybrid else "/listen/"
    if primary:
        route = "/primary" + route
    elif smart:
        route = "/smart" + route
    with connect("ws://127.0.0.1:8766" + route + language,
                 origin="http://127.0.0.1:8765", compression=None) as ws:
        def send():
            for block, quiet, final in packets(signal, start):
                ws.send(bytes([int(final) | (2 if quiet else 0)]) + block.tobytes())

        start = perf_counter()
        worker = Thread(target=send, daemon=True)
        worker.start()
        while True:
            data = json.loads(ws.recv(timeout=15 + len(signal)/16000))
            events.append((perf_counter()-start, data["text"]))
            if sources is not None:
                sources.append(data.get("source", "gama"))
            if data["final"]:
                if data.get("source", "gama") not in (("gama","shruti") if primary else ("gama",)):
                    raise RuntimeError("Unexpected final caption source")
                if metadata is not None:
                    metadata.update(acoustic=data.get("acoustic"), languages=data.get("languages"))
                    if primary:
                        metadata.update(decision=data["decision"],source=data["source"],
                                        strong=data.get("strongRoute", False),
                                        skipped_tail=data["skippedTail"])
                        if "beforeStable" in data:
                            metadata["before_stable"] = data["beforeStable"]
                            old = data["beforeStable"] or data["text"]
                            replay = events[:-1] + [(events[-1][0], old)]
                            metadata["old_stable_ms"] = metrics(replay,"",len(signal)/16000)["stable_ms"]
                    if smart or primary:
                        if "reviewPair" not in data:
                            raise RuntimeError("Start an updated Swara worker with automatic review")
                        metadata.update(pair=data["reviewPair"],ready=data["reviewReady"],fused=data.get("fused",False),
                                        reviewed=data["reviewed"],original=data.get("original"))
                        if "beforeWords" in data:
                            metadata["before_words"] = data["beforeWords"]
                        if "spellingChanged" in data:
                            metadata["spelling_changed"] = data["spellingChanged"]
                break
        worker.join()
    return events, bool(data.get("verified"))


class SraVaani(LocalSraVaani):
    def run(self, signal):
        with self.torch.inference_mode():
            stream = self.model.new_stream()
            events = []
            start = perf_counter()
            for block, _, _ in packets(signal, start):
                text = self.model.stream_audio(stream, block)
                events.append((perf_counter()-start, text or ""))
            text = self.model.finalize(stream)
            events.append((perf_counter()-start, text or ""))
            return events


def latin(text):
    return Counter(normalize(t) for t in re.findall("[A-Za-z]+(?:['’][A-Za-z]+)*", text))


def metrics(events, ref, duration):
    end, text = events[-1]
    final = words(text)
    first = next((t for t, draft in events if normalize(draft)), None)
    stable = None
    for t, draft in reversed(events):
        if not final or words(draft)[:1] != final[:1]:
            break
        stable = t
    native = "஀-௿" if re.search("[஀-௿]", ref) else "ഀ-ൿ"
    result = dict(text=text, first_ms=round(1000*first) if first is not None else None,
                  stable_ms=round(1000*stable) if stable is not None else None,
                  tail_ms=round(1000*(end-duration)), latin_hits=sum((latin(ref)&latin(text)).values()),
                  latin_total=sum(latin(ref).values()),
                  both_scripts=bool(latin(text) and re.search("["+native+"]", text)))
    score(ref, result)
    return result


def replay(manifest, engine, model=None, right=None):
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        for name, lang, ref in csv.reader(source, delimiter="\t"):
            x = audio(manifest.parent/name)
            sources = []
            metadata = {}
            if model is not None:
                events = model.run(x)
                verified = False
            else:
                events, verified = gama(x, lang if engine.endswith("-pair") else "auto",
                                        engine.startswith("hybrid-"), sources, metadata)
            record = dict(file=name, language=lang, engine=engine,
                          english_review=verified,
                          lookahead_ms=right*80 if right is not None else None,
                          sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                          **metrics(events, ref, len(x)/16000))
            if sources:
                record.update(metadata)
                first = next((i for i, (_, draft) in enumerate(events) if normalize(draft)), None)
                record["first_source"] = sources[first] if first is not None else None
                record["first_draft"] = events[first][1] if first is not None else ""
            print(json.dumps(record, ensure_ascii=False), flush=True)


def replay_captured(args):
    import torch
    from sravaani_graph import CapturedEncoder

    torch.set_num_threads(1)
    with torch.jit.optimized_execution(False):
        model = SraVaani(args.model, args.right[0], capture=True)
        original = model.model.encoder
        encoders = {}
        for right in args.right:
            model.model.set_att_context_size([70, right])
            if right not in encoders:
                cfg = model.model.config
                frames = cfg.pre_encode_cache_size + cfg.chunk_size
                encoders[right] = CapturedEncoder(original, frames)
                model.model.encoder = encoders[right]
                elapsed, _ = model.run(audio(args.primer))[-1]
                print(f"Warm-up for {right * 80} ms took {elapsed:.2f} s", file=sys.stderr)
            model.model.encoder = encoders[right]
            replay(args.manifest, "sravaani-graph", model, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="TSV columns: WAV filename, language, reference")
    parser.add_argument("--engine", choices=["gama-auto","gama-pair","hybrid-auto","hybrid-pair",
                                             "sravaani"], required=True)
    parser.add_argument("--model", type=Path, help="Trusted local SraVaani 1.0 Live folder")
    parser.add_argument("--right", choices=[0,1,6,13], type=int, nargs="+", default=[1],
                        help="Ordered right contexts, in 80 ms frames. Repeat to test warm runs.")
    parser.add_argument("--cuda-graph", action="store_true", help="Capture SraVaani encoder on CUDA")
    parser.add_argument("--primer", type=Path, help="Speech WAV for CUDA warm-up before scoring")
    args = parser.parse_args()
    if args.cuda_graph and (args.engine != "sravaani" or not args.primer):
        parser.error("--cuda-graph requires --engine sravaani and --primer WAV")
    if args.primer and not args.cuda_graph:
        parser.error("--primer requires --cuda-graph")
    silence = np.zeros(16000, dtype="f")
    if args.engine == "sravaani":
        if not args.model or not (args.model/"model-asr-streaming.fp16.ts").is_file():
            parser.error("Supply a complete, trusted local SraVaani-1.0-live snapshot with --model")
        if args.cuda_graph:
            import torch
            if not torch.cuda.is_available():
                parser.error("--cuda-graph requires a CUDA device")
            return replay_captured(args)
        model = SraVaani(args.model, args.right[0])
        for right in args.right:
            model.model.set_att_context_size([70, right])
            model.run(silence)
            replay(args.manifest, args.engine, model, right)
    else:
        hybrid = args.engine.startswith("hybrid-")
        if hybrid:
            from urllib.request import urlopen
            with urlopen("http://127.0.0.1:8765/engines", timeout=3) as response:
                if not json.load(response).get("drafts"):
                    parser.error("Start Swara with --hybrid and wait for early drafts")
        gama(silence, "auto", hybrid)
        replay(args.manifest, args.engine, right=DRAFT_RIGHT if hybrid else None)


if __name__ == "__main__":
    main()
