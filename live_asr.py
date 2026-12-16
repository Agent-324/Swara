"""Loopback speech service. Each websocket owns one caller's acoustic history."""
import json
import re
from http.client import HTTPConnection, HTTPException
import os
import sys
import torch
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from gama_stream import Gama, PROMPTS, Stream, recent_script
from indic_asr import IndicRecognizer
from speech_gate import Gate, load_detector
from call_memory import CallMemory


def english_check(audio):
    connection = HTTPConnection("127.0.0.1", 8765, timeout=0.65)
    try:
        connection.request("POST", "/verify-english", audio.tobytes(),
                           {"Content-Type": "application/octet-stream"})
        response = connection.getresponse()
        return json.loads(response.read()) if response.status == 200 else {}
    except (OSError, HTTPException, ValueError):
        return {}
    finally:
        connection.close()


def english_anchor(word):
    # Compare common regular plural variants without rewriting either transcript.
    if len(word) >= 5 and word.endswith("ies") and word[-4] not in "aeiou":
        return word[:-3] + "y"
    if len(word) >= 5 and word.endswith("s") and not word.endswith(("ss", "is", "us")):
        return word[:-1]
    return word


def prefer_english(text, review, hint):
    candidate = review.get("text", "")
    if not candidate or not text or hint or review.get("probability", 0) < 0.85:
        return False
    if re.findall(r"\d+", text) != re.findall(r"\d+", candidate):
        return False
    latin = re.findall("[a-z]+", text.lower())
    proposed = re.findall("[a-z]+", candidate.lower())
    if not proposed or len(proposed) > 2 * len(text.split()) + 2:
        return False
    if len(proposed) * 2 < len(text.split()):
        return False
    if not latin:
        return len(text.split()) <= 2 and len(set(proposed)) == 1
    anchors = {english_anchor(w) for w in latin}
    shared = anchors & {english_anchor(w) for w in proposed}
    return bool(set(latin) & set(proposed)) and len(shared) >= len(anchors) * 0.5


def run():
    gpu = "--cpu" not in sys.argv and torch.cuda.is_available()
    chunk = 1 if gpu else 7
    if not gpu:
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) - 1)))
    model = Gama("cuda" if gpu else "cpu")
    if gpu:
        model.prepare_graph()
    # CUDA handles and the captured graph stay on a single warmed inference thread.
    inference = ThreadPoolExecutor(max_workers=1)
    indic = IndicRecognizer()
    detector = load_detector()
    checks = ThreadPoolExecutor(max_workers=1)
    reviews = ThreadPoolExecutor(max_workers=1)

    def warmup():
        stream = Stream(model, chunk=chunk)
        for _ in range(9):
            stream.live_frame(np.zeros(1280, dtype=np.float32))
        stream.finish()
        # Silence skips word pooling. Initialize those kernels before a caller arrives.
        stream.tokens = ["warmup"]
        stream.token_frames = [0]
        stream.word_vectors()

    inference.submit(warmup).result()

    def handle(socket):
        filtered = socket.request.path.startswith("/filtered/")
        if filtered and detector is None:
            socket.close(1011, "Speech detector unavailable")
            return
        gate = Gate(detector) if filtered else None
        memory = CallMemory()
        lang = socket.request.path.removeprefix("/filtered/" if filtered else "/listen/")
        if lang not in PROMPTS:
            socket.close(1008, "Unknown language")
            return
        stream = inference.submit(Stream, model, lang, chunk=chunk).result()
        frames = 0
        sequence = 0
        phrase = 0
        previous = ""
        opening, check = [], None
        audio, review = [], None
        previous_end = 0
        try:
            for packet in socket:
                if packet == "drain":
                    socket.send(json.dumps({"drained": True}))
                    return
                if isinstance(packet, str):
                    try:
                        message = json.loads(packet)
                    except ValueError:
                        message = None
                    if not isinstance(message, dict):
                        socket.close(1003, "Invalid correction")
                        return
                    if message.get("action") == "forget":
                        memory.forget()
                        socket.send(json.dumps({"forgotten": True}))
                    elif message.get("action") == "correct":
                        ok = memory.correct(message.get("phrase"), message.get("index"),
                                            message.get("replacement"))
                        socket.send(json.dumps(dict(correction=ok, phrase=message.get("phrase"),
                                                    index=message.get("index"))))
                    continue
                if not isinstance(packet, bytes) or len(packet) != 5121:
                    socket.close(1003, "Expected 80 ms of mono float audio")
                    return
                samples = np.frombuffer(packet, dtype="<f4", offset=1).copy()
                if not np.isfinite(samples).all():
                    socket.close(1003, "Invalid audio")
                    return
                sequence += 1
                end = bool(packet[0] & 1)
                incoming = gate.feed(sequence, samples, end) if gate else [(sequence, samples, end)]
                for index, samples, final in incoming:
                    frames += 1
                    final = final or frames >= 375
                    start = perf_counter()
                    quiet = index > gate.last if gate else bool(packet[0] & 2)
                    if gpu and lang in ("auto", "en") and frames <= 100:
                        audio.append(samples)
                        if not quiet and review:
                            review.cancel()
                            review = None
                        if quiet and not final and review is None and frames >= 8:
                            review = reviews.submit(english_check, np.concatenate(audio))
                    if frames == 1 and start - previous_end > 4:
                        stream.previous_script = None
                    if lang == "auto" and frames <= 28:
                        opening.append(samples)
                        if frames == 28 and not final:
                            check = checks.submit(indic.opening_hint, np.concatenate(opening))
                    # Never delay a caption for a late or failed CPU check.
                    if final and check and check.done() and not check.exception():
                        stream.opening_hint = check.result()
                    text = inference.submit(stream.live_frame, samples, final).result()
                    verified = False
                    if final and review and frames <= 100 and not stream.opening_hint and text:
                        # The faster batched tail can finish before the parallel review.
                        # Wait only on this socket, never on the shared GPU worker.
                        try:
                            result = review.result(timeout=max(0, 0.145 - (perf_counter() - start)))
                        except TimeoutError:
                            result = {}
                        if prefer_english(text, result, stream.opening_hint):
                            text = result["text"]
                            stream.detected = "en"
                            verified = True
                    editable, adapted = [], []
                    if final and text and lang == "auto":
                        raw, vectors = inference.submit(stream.word_vectors).result()
                        if verified and result["probability"] >= 0.95:
                            memory.observe(phrase, raw, vectors, text)
                        text, editable, adapted = memory.apply(phrase, text, raw, vectors)
                    elif not final and text and memory.examples:
                        matches = memory.draft_matches(text.split())
                        if matches:
                            raw, vectors = inference.submit(stream.word_vectors).result()
                            if raw == text.split():
                                text, adapted = memory.revise_draft(raw, vectors, matches)
                    if final or text != previous:
                        socket.send(json.dumps(dict(
                            editable=editable, adapted=adapted,
                            phrase=phrase, frame=index, verified=verified, onset=gate.onset if gate else None,
                            last=gate.last if gate else None, text=text, final=final, language=stream.detected,
                            ms=round((perf_counter() - start) * 1000),
                        )))
                    previous = text
                    if final:
                        if review:
                            review.cancel()
                        audio, review = [], None
                        if check:
                            check.cancel()
                        opening, check = [], None
                        frames = 0
                        phrase += 1
                        stream = inference.submit(Stream, model, lang, chunk=chunk).result()
                        previous_end = perf_counter()
                        stream.previous_script = recent_script(text)
                        previous = ""
        except ConnectionClosed:
            return

    def health(connection, request):
        if request.path == "/ready":
            response = connection.respond(200, "gama-ready")
            response.headers["X-ASR-Device"] = model.device
            response.headers["X-ASR-Filter"] = "1" if detector else "0"
            return response

    with serve(handle, "127.0.0.1", 8766, max_size=5121, compression=None, process_request=health,
               origins=["http://127.0.0.1:8765", "http://localhost:8765"]) as server:
        print("Streaming ASR ready", model.device, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    run()
