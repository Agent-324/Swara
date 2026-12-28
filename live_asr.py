"""Loopback speech service. Each websocket owns one caller's acoustic history."""
import json
import re
from http.client import HTTPConnection, HTTPException
import os
import sys
from collections import deque
import torch
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from gama_stream import Gama, PROMPTS, SCRIPTS, Stream, recent_script
from indic_asr import IndicRecognizer
from speech_gate import Gate, load_detector
from call_memory import CallMemory
from automatic_review import PauseReview, ReviewPool, combine
from shruti_primary import decision, protects_drafts
from stable_caption import refine
from word_selection import call_spellings, recover_english
import shruti_review
from functools import partial
from routing import LanguageProbe, evidence, prefer_gama
from code_mix import english_forms, opening_name, repair_script, written_languages
from sravaani_live import DraftEngine, OpeningDraft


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


def quiet_tail(samples, peak):
    """Start review up to one packet early without moving the speech endpoint."""
    return peak > 0.001 and float(np.max(np.abs(samples[-240:]))) < peak * 0.02


def english_anchor(word):
    # Compare common regular plural variants without rewriting either transcript.
    if len(word) >= 5 and word.endswith("ies") and word[-4] not in "aeiou":
        return word[:-3] + "y"
    if len(word) >= 5 and word.endswith("s") and not word.endswith(("ss", "is", "us")):
        return word[:-1]
    return word


def english_eligible(text):
    """Skip the English verifier when its answer would always be rejected."""
    if not re.search("[a-zA-Z]", text):
        return len(text.split()) <= 2
    return all(len({word for word in text.split() if len(re.findall(script, word)) >= 2}) < 2
               for script in SCRIPTS.values())


def prefer_english(text, review, hint, *, automatic=True):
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
    if automatic and not english_eligible(text):
        return False
    anchors = {english_anchor(w) for w in latin}
    shared = anchors & {english_anchor(w) for w in proposed}
    return bool(set(latin) & set(proposed)) and len(shared) >= len(anchors) * 0.5


def run():
    shruti_review.configure(sys.argv)
    demo_child = "--demo-child" in sys.argv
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
    fast = "--fast-shruti" in sys.argv
    probe = LanguageProbe() if "--route-confidence" in sys.argv else None
    recognize = partial(shruti_review.recognize, scored=probe is not None)
    pairs = ReviewPool(recognize, shruti_review.available(), interruptible=fast)
    def warm_pairs():
        for lang in sorted(pairs.installed):
            shruti_review.recognize(np.full(8000, .002, dtype=np.float32),lang)
    # The demo already uses the HTTP worker's Shruti packs for final review.
    if pairs.installed and not demo_child:
        pairs.executor.submit(warm_pairs)
    drafts = None
    if gpu and "--hybrid" in sys.argv:
        try:
            drafts = inference.submit(DraftEngine).result()
            print("SraVaani early drafts ready", flush=True)
        except Exception as exc:
            print("Continuing with Gama only:", exc, flush=True)
            torch.cuda.empty_cache()

    def handle(socket):
        route = socket.request.path
        primary_mode = route.startswith("/primary/")
        smart = primary_mode or route.startswith("/smart/")
        if primary_mode:
            route = route.removeprefix("/primary")
        elif smart:
            route = route.removeprefix("/smart")
        hybrid = not primary_mode and route.startswith("/hybrid/")
        if hybrid:
            route = route.removeprefix("/hybrid")
        filtered = route.startswith("/filtered/")
        if filtered and detector is None:
            socket.close(1011, "Speech detector unavailable")
            return
        gate = Gate(detector, live_call=demo_child) if filtered else None
        memory = CallMemory()
        lang = route.removeprefix("/filtered/" if filtered else "/listen/")
        if lang not in PROMPTS:
            socket.close(1008, "Unknown language")
            return
        smart = smart and lang in ("auto", "ta", "ml") and bool(pairs.installed)
        specialist = PauseReview(pairs, lang, anticipate=fast and primary_mode) if smart else None
        stream = inference.submit(Stream, model, lang, chunk=chunk).result()
        preview = OpeningDraft(drafts, lang) if hybrid else None
        frames = 0
        sequence = 0
        phrase = 0
        previous = ""
        drafts_seen = deque(maxlen=8)
        probe_job = None
        opening, early, check, recheck = [], None, None, None
        audio, review = [], None
        voice_peak = 0.0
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
                    if lang == "auto" and frames <= 52:
                        opening.append(samples)
                        if frames == 10 and not final and (not previous or re.match(SCRIPTS["hi"], previous)):
                            early = checks.submit(indic.opening_hint, np.concatenate(opening))
                        if frames == 28 and not final:
                            check = checks.submit(indic.opening_hint, np.concatenate(opening))
                        # Re-evaluate ambiguous openings on the first silent packet.
                        # The CPU decoder runs inside the existing endpoint window.
                        if not quiet and recheck:
                            recheck.cancel()
                            recheck = None
                        if (quiet and not final and not recheck and frames >= 14
                                and re.search(SCRIPTS["hi"], previous)
                                and re.search("[A-Za-z஀-௿ഀ-ൿ]", previous)):
                            recheck = checks.submit(indic.opening_hint, np.concatenate(opening[:-1]))
                    # Never delay a caption for a late or failed CPU check.
                    hint = check.result() if check and check.done() and not check.exception() else None
                    # Bit 2 requests pause review. Bit 3 allows a voice listener
                    # to start it on the fading tail of the last speech packet.
                    anticipate = False
                    if packet[0] & 8 and gate and not quiet and not final:
                        voice_peak = max(voice_peak * 0.97, float(np.max(np.abs(samples))))
                        anticipate = frames >= 8 and quiet_tail(samples, voice_peak)
                    if (packet[0] & 4 and gate and not final and previous
                            and (index - gate.last == 1 or anticipate) and not memory.learned):
                        socket.send(json.dumps(dict(
                            pauseReview=True, anticipate=anticipate, onset=gate.onset, last=gate.last,
                            text=previous, languages=written_languages(previous),
                        )))
                    if specialist:
                        routing_hint = hint
                        if (primary_mode and quiet and not hint and early and early.done()
                                and not early.cancelled() and not early.exception()
                                and not re.search("[஀-௿ഀ-ൿ]", previous)):
                            routing_hint = early.result()
                        specialist.feed(samples,quiet,final,previous,routing_hint,
                                        measurement=evidence(probe_job) if quiet else None)
                    if final:
                        stream.opening_hint = hint
                    # A complete, timely specialist result can bypass the GPU tail.
                    # Keep the full Gama final for ambiguous or potentially English turns.
                    early_final = specialist.result() if final and primary_mode and specialist and quiet else None
                    skip_tail = (early_final and not memory.learned and not recheck
                                 and previous and not english_eligible(previous)
                                 and decision(previous, early_final, specialist.code, hint=hint, strong=specialist.strong) == "shruti"
                                 and (specialist.strong and specialist.code not in written_languages(previous)
                                      or not prefer_gama(previous, early_final, drafts_seen, evidence(probe_job)))
                                 and (not fast or protects_drafts(previous, early_final, drafts_seen, specialist.code)))
                    text = previous if skip_tail else inference.submit(stream.live_frame, samples, final).result()
                    if (probe and primary_mode and specialist and lang=="auto" and not final
                            and not quiet and 16 <= frames <= 80 and frames % 8 == 0):
                        probe_job = inference.submit(probe.measure, stream)
                    original = text
                    if final and not skip_tail and lang == "auto" and text:
                        if recheck and recheck.done() and not recheck.exception() and frames <= 55:
                            text = repair_script(text, recheck.result())
                            hint = recheck.result() or hint
                        if stream.opening_hint and frames <= 80:
                            text = opening_name(text, stream.opening_hint)
                    elif text and not final and lang == "auto" and frames <= 80:
                        if not hint and early and early.done() and not early.exception():
                            hint = early.result()
                        text = opening_name(text, hint, draft=True)
                    source = "gama"
                    if preview is not None:
                        text, source = inference.submit(preview.choose, text, samples, frames, final).result()
                        if preview.engine is None:
                            preview = None
                    verified = False
                    if (final and review and frames <= 100 and not stream.opening_hint
                            and text and text == original and (not smart or english_eligible(text))):
                        # The faster batched tail can finish before the parallel review.
                        # Wait only on this socket, never on the shared GPU worker.
                        try:
                            budget = 0 if smart else max(0, 0.145 - (perf_counter() - start))
                            result = review.result(timeout=budget)
                        except TimeoutError:
                            result = {}
                        if prefer_english(text, result, stream.opening_hint, automatic=lang == "auto"):
                            text = result["text"]
                            stream.detected = "en"
                            verified = True
                    base = None
                    pair = None
                    ready = False
                    reason = "no-pair" if primary_mode and final else None
                    fused = False
                    before_words = None
                    before_stable = None
                    vectors_job = None
                    if final and specialist:
                        pair = specialist.code
                        alternate = specialist.result()
                        ready = bool(alternate)
                        if primary_mode:
                            reason = decision(text, alternate, pair, hint=hint,
                                              verified=verified, corrections=bool(memory.learned),
                                              strong=specialist.strong)
                            if (reason=="shruti" and not skip_tail
                                    and not (specialist.strong and pair not in written_languages(text))
                                    and prefer_gama(text, alternate, drafts_seen, evidence(probe_job))):
                                reason="gama-confidence"
                            if reason == "shruti":
                                replacement = english_forms(alternate)
                                guide = english_forms(text)
                                adjusted = refine(guide, replacement, pair, drafts_seen)
                                if adjusted != replacement:
                                    before_stable = call_spellings(replacement)
                                    replacement = adjusted
                                if fast and not protects_drafts(guide, replacement, drafts_seen, pair):
                                    reason = "protected-draft"
                                    before_stable = None
                                else:
                                    if replacement != guide:
                                        base = text
                                    text, source = replacement, "shruti"
                                    stream.detected = pair
                        elif alternate and text and not verified and not memory.learned:
                            # Overlap the text alignment with the existing GPU word lookup.
                            if lang == "auto":
                                vectors_job = inference.submit(stream.word_vectors)
                            primary, secondary = english_forms(text), english_forms(alternate)
                            merged = combine(primary, secondary, pair)
                            selected = recover_english(merged, secondary, pair, drafts_seen)
                            if selected != merged:
                                before_words, merged = merged, selected
                            if merged != primary:
                                base, text = text, merged
                                fused = merged != secondary
                                stream.detected = pair
                    editable, adapted = [], []
                    if final and text and lang == "auto" and source != "shruti":
                        raw, vectors = (vectors_job or inference.submit(stream.word_vectors)).result()
                        if verified and result["probability"] >= 0.95:
                            memory.observe(phrase, raw, vectors, text)
                        text, editable, adapted = memory.apply(phrase, text, raw, vectors)
                    elif not final and text and source == "gama" and memory.examples:
                        matches = memory.draft_matches(text.split())
                        if matches:
                            raw, vectors = inference.submit(stream.word_vectors).result()
                            if raw == text.split():
                                text, adapted = memory.revise_draft(raw, vectors, matches)
                    if final or text != previous:
                        if not final and specialist and source == "gama" and text:
                            drafts_seen.append(text)
                        display = text
                        if final and not base and not verified and not adapted and lang in ("auto", "ta", "ml"):
                            display = english_forms(text)
                        spelling_changed = False
                        if specialist and source in ("gama","shruti") and not verified and not adapted and not memory.learned:
                            rendered = call_spellings(display)
                            spelling_changed = rendered != display
                            if final and spelling_changed and before_words is None:
                                before_words = display
                            display = rendered
                        languages = written_languages(display)
                        acoustic = hint[0] if hint and hint[0] in languages else None
                        socket.send(json.dumps(dict(
                            editable=editable, adapted=adapted, source=source,
                            phrase=phrase, frame=index, verified=verified, onset=gate.onset if gate else None,
                            last=gate.last if gate else None, text=display, final=final,
                            languages=languages, language=acoustic or stream.detected, acoustic=acoustic,
                            original=english_forms(base) if base else (original if final and display != original and not verified and not adapted else None),
                            decision=reason,
                            strongRoute=bool(final and specialist and specialist.strong),
                            skippedTail=bool(skip_tail),
                            beforeStable=before_stable,
                            reviewPair=pair, reviewReady=ready, reviewed=base is not None, fused=fused,
                            beforeWords=before_words, spellingChanged=spelling_changed,
                            ms=round((perf_counter() - start) * 1000),
                        )))
                    previous = text
                    if final:
                        drafts_seen.clear()
                        probe_job = None
                        if specialist:
                            specialist.cancel()
                            specialist = PauseReview(pairs, lang, anticipate=fast and primary_mode)
                        if review:
                            review.cancel()
                        audio, review = [], None
                        voice_peak = 0.0
                        if early:
                            early.cancel()
                        if check:
                            check.cancel()
                        if recheck:
                            recheck.cancel()
                        opening, early, check, recheck = [], None, None, None
                        frames = 0
                        phrase += 1
                        stream = inference.submit(Stream, model, lang, chunk=chunk).result()
                        preview = OpeningDraft(drafts, lang) if hybrid else None
                        previous_end = perf_counter()
                        stream.previous_script = recent_script(text)
                        previous = ""
        except ConnectionClosed:
            return
        finally:
            if specialist:
                specialist.cancel()

    def health(connection, request):
        if request.path == "/ready":
            response = connection.respond(200, "gama-ready")
            response.headers["X-ASR-Device"] = model.device
            response.headers["X-ASR-Filter"] = "1" if detector else "0"
            response.headers["X-ASR-Drafts"] = "1" if drafts and drafts.enabled else "0"
            response.headers["X-ASR-Pairs"] = ",".join(sorted(pairs.installed))
            response.headers["X-ASR-Routing"] = "1" if probe else "0"
            response.headers["X-ASR-Fast"] = "1" if fast else "0"
            response.headers["X-ASR-Primary"] = "1"
            response.headers["X-ASR-ML-Adapted"] = "1" if shruti_review.ADAPTED else "0"
            response.headers["X-ASR-ML-Encoder"] = "1" if shruti_review.ENCODER else "0"
            return response

    with serve(handle, "127.0.0.1", 8766, max_size=5121, compression=None, process_request=health,
               origins=["http://127.0.0.1:8765", "http://localhost:8765"]) as server:
        print("Streaming ASR ready", model.device, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    run()
