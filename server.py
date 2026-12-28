import json
import os
from http.client import HTTPConnection, HTTPException
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter

import numpy as np
for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]

import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from indic_asr import IndicRecognizer
import gemini_asr
import shruti_review
from translation.live import LocalTranslation
from tts.service import LocalVoice, MAX_REQUEST

ROOT = Path(__file__).resolve().parent
gemini_key = os.environ.pop("GEMINI_API_KEY", "").strip()
gpu = "--cpu" not in sys.argv and ctranslate2.get_cuda_device_count() > 0
demo_child = "--demo-child" in sys.argv
backend = "turbo" if gpu and (ROOT / "turbo/ready").exists() else "model"
model = None
decoder = threading.Lock()
indic = None
indic_decoder = threading.Lock()
prompts = {
    "hi": "मैंने meeting का link share किया है।",
    "ml": "ഞാൻ meeting link അയച്ചിട്ടുണ്ട്.",
    "ta": "நான் meeting link அனுப்பினேன்.",
}


def recognize(samples, language):
    global model, indic
    if not language.endswith("-native"):
        with decoder:
            if model is None:
                # Leave room for the speech synthesizer on laptop GPUs.
                precision = "int8_float16" if demo_child else "float16"
                model = WhisperModel(str(ROOT / backend), device="cuda" if gpu else "cpu",
                                     compute_type=precision if gpu else "int8", cpu_threads=6,
                                     local_files_only=True)
    automatic = language == "auto"
    if automatic:
        with decoder:
            _, _, scores = model.detect_language(samples)
        language = next(code for code, _ in scores if code in ("en", "hi", "ml", "ta"))
        if language in ("ml", "ta"):
            language += "-native"
    if language.endswith("-native"):
        with indic_decoder:
            if indic is None:
                indic = IndicRecognizer()
            text = indic.transcribe(samples, language.split("-")[0], auto=automatic)
        return text, "IndicConformer", "cpu"
    with decoder:
        text = whisper_caption(samples, language)
    return text, "Whisper " + ("Large v3 Turbo" if backend == "turbo" else "Small"), model.model.device


def whisper_caption(samples, language):
    parts, _ = model.transcribe(
        samples, language=language, initial_prompt=prompts.get(language),
        temperature=0, beam_size=1, no_repeat_ngram_size=5, condition_on_previous_text=False,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=450),
    )
    return " ".join(part.text.strip() for part in parts)


def check_english(samples, *, warmup=False):
    """Check a possible English phrase without queuing behind other calls."""
    if not gpu or model is None or not decoder.acquire(blocking=False):
        return {}
    try:
        encoded = model.encode(pad_or_trim(model.feature_extractor(samples)))
        language, probability = model.model.detect_language(encoded)[0][0]
        if not warmup and (language != "<|en|>" or probability < 0.85):
            return {}
        tokenizer = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="en")
        prompt = [*tokenizer.sot_sequence, tokenizer.no_timestamps]
        result = model.model.generate(
            encoded, [prompt], beam_size=1, return_scores=True, return_no_speech_prob=True,
            suppress_blank=True, no_repeat_ngram_size=5, max_length=96,
        )[0]
        if result.no_speech_prob > 0.6 or result.scores[0] < -0.85:
            return {}
        return dict(text=tokenizer.decode(result.sequences_ids[0]).strip(), probability=probability)
    finally:
        decoder.release()


def warmup_pairs():
    # Full phrase uses the HTTP process, separate from the fast WS worker.
    # Load weights during Gama startup instead of the first speech pause.
    for code in shruti_review.available():
        try:
            shruti_review.load(code)
        except Exception as error:
            print("Local review warmup failed:", code, type(error).__name__)


def warmup_review():
    silence = np.zeros(16000, dtype=np.float32)
    recognize(silence, "en")
    check_english(silence, warmup=True)


class Handler(BaseHTTPRequestHandler):
    def log_request(self, *args):
        if "--demo-child" not in sys.argv:
            super().log_request(*args)

    def respond(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            # A caller may hang up while synthesis is finishing.
            self.close_connection = True

    def do_GET(self):
        if self.path == "/":
            self.respond((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/engines":
            probe = HTTPConnection("127.0.0.1", 8766, timeout=0.5)
            device = None
            filtered = False
            drafts = False
            review_pairs = []
            has_primary = False
            ml_adapted = False
            fast_shruti = False
            route_confidence = False
            ml_encoder = False
            try:
                probe.request("GET", "/ready")
                response = probe.getresponse()
                available = response.read(32) == b"gama-ready"
                device = response.getheader("X-ASR-Device")
                filtered = response.getheader("X-ASR-Filter") == "1"
                drafts = response.getheader("X-ASR-Drafts") == "1"
                review_pairs = response.getheader("X-ASR-Pairs","").split(",")
                has_primary = response.getheader("X-ASR-Primary") == "1"
                ml_adapted = response.getheader("X-ASR-ML-Adapted") == "1"
                route_confidence = response.getheader("X-ASR-Routing") == "1"
                fast_shruti = response.getheader("X-ASR-Fast") == "1"
                ml_encoder = response.getheader("X-ASR-ML-Encoder") == "1"
            except (OSError, HTTPException):
                available = False
            finally:
                probe.close()
            loading = not available and worker is not None and worker.poll() is None
            self.respond(json.dumps({"gama": available, "loading": loading, "device": device,
                                     "shruti": shruti_review.available(), "drafts": drafts,
                                     "autoReview": {"ta","ml"}.issubset(review_pairs),
                                     "shrutiPrimary": has_primary and {"ta","ml"}.issubset(review_pairs),
                                     "mlAdapted": ml_adapted,
                                     "routeConfidence": route_confidence,
                                     "mlEncoder": ml_encoder, "fastShruti": fast_shruti,
                                     "filtered": filtered, "gemini": bool(gemini_key),
                                     "geminiLive": live_ready.is_set()}).encode(),
                         "application/json")
        elif self.path == "/translation":
            self.respond(json.dumps({"state": translator.state}).encode(), "application/json")
        elif self.path == "/live-voice.js":
            self.respond((ROOT / "live-voice.js").read_bytes(), "text/javascript")
        elif self.path == "/live-translation.js":
            self.respond((ROOT / "live-translation.js").read_bytes(), "text/javascript")
        elif self.path == "/capture.js":
            self.respond((ROOT / "capture.js").read_bytes(), "text/javascript")
        elif self.path == "/live-capture.js":
            self.respond((ROOT / "live-capture.js").read_bytes(), "text/javascript")
        else:
            self.send_error(404)

    def translate_turn(self):
        if self.headers.get("Origin") not in ("http://127.0.0.1:8765", "http://localhost:8765"):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                return self.send_error(400)
            body = json.loads(self.rfile.read(size))
        except (ValueError, RecursionError):
            return self.send_error(400)
        status, result = translator.translate(body)
        self.respond(json.dumps(result).encode(), "application/json", status)

    def voice_turn(self):
        if self.headers.get("Origin") not in ("http://127.0.0.1:8765", "http://localhost:8765"):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/octet-stream":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_error(400)
        start = self.path == "/voice/start"
        if not (size == 0 if start else 0 < size <= MAX_REQUEST):
            return self.send_error(400)
        status, wav = voice.request(None if start else self.rfile.read(size))
        self.respond(wav, "audio/wav", status)

    def do_POST(self):
        if self.path in ("/voice/start", "/speak"):
            return self.voice_turn()
        if self.path == "/translate":
            return self.translate_turn()
        local_review = self.path.startswith("/local-review/")
        cloud = self.path.startswith("/gemini-caption/")
        prefix = "/local-review/" if local_review else "/gemini-caption/" if cloud else "/caption/"
        language = self.path.removeprefix(prefix)
        verify = self.path == "/verify-english"
        if not verify and (self.path != prefix + language or language not in (
            "auto", "en", "hi", "ml", "ta", "hi-native", "ml-native", "ta-native"
        )):
            return self.send_error(404)
        if local_review:
            if language not in shruti_review.available():
                return self.send_error(404)
            if self.headers.get("Origin") not in ("http://127.0.0.1:8765", "http://localhost:8765"):
                return self.send_error(403)
        if cloud:
            if language.endswith("-native"):
                return self.send_error(404)
            if self.headers.get("Origin") not in ("http://127.0.0.1:8765", "http://localhost:8765"):
                return self.send_error(403)
            if not gemini_key:
                return self.respond(b'{"error":"Set GEMINI_API_KEY to enable Gemini."}',
                                    "application/json", 503)
        if self.headers.get("Content-Type") != "application/octet-stream":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_error(400)
        if not 0 < size <= 16000 * (30 if local_review else 8) * 4 or size % 4:
            return self.send_error(400)
        samples = np.frombuffer(self.rfile.read(size), dtype="<f4")
        if not np.isfinite(samples).all():
            return self.send_error(400)
        if verify:
            return self.respond(json.dumps(check_english(samples)).encode(), "application/json")
        start = perf_counter()
        if local_review:
            text = shruti_review.recognize(samples, language)
            if text is None:
                return self.respond(b'{"error":"Local review unavailable"}', "application/json", 503)
            engine, device = "Shruti", "cpu"
        elif cloud:
            try:
                text = gemini_asr.transcribe(samples, language, gemini_key)
            except gemini_asr.GeminiError as error:
                return self.respond(json.dumps({"error": str(error)}).encode(),
                                    "application/json", 502)
            engine, device = "Gemini Transcribe 1", "cloud"
        else:
            text, engine, device = recognize(samples, language)
        result = dict(text=text, ms=round((perf_counter() - start) * 1000),
                      engine=engine, device=device)
        self.respond(json.dumps(result).encode(), "application/json")


if __name__ == "__main__":
    shruti_review.configure_server(sys.argv[1:])
    if "--gemini" in sys.argv and not gemini_key:
        from getpass import getpass
        gemini_key = getpass("Gemini API key (blank for local only): ").strip()
    http = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    worker = None
    translator = LocalTranslation()
    runtime = ROOT / ".gama-env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    voice = LocalVoice(runtime, gpu)
    if "--eager-voice" in sys.argv:
        voice.command.append("--eager")
    if "--base-voice" in sys.argv:
        voice.command.append("--base")
    elif "--experimental-ml-voice" in sys.argv:
        voice.command.append("--experimental-ml")
    else:
        if "--decoder-voice=strong" in sys.argv:
            voice.command.append("--decoder=strong")
        elif "--decoder-voice" in sys.argv:
            voice.command.append("--decoder")
        if "--expressive-voice" in sys.argv:
            voice.command.append("--expressive")
    live_ready = threading.Event()
    if gemini_key:
        try:
            import gemini_live
            live_ready = gemini_live.start(gemini_key)
        except ImportError:
            print("Install websockets in .venv for Gemini Live.", flush=True)
    try:
        if runtime.exists() and (ROOT / "gama/model.nemo").exists():
            args = [] if gpu else ["--cpu"]
            if demo_child:
                args.append("--demo-child")
            if "--route-confidence" in sys.argv:
                args.append("--route-confidence")
            if "--fast-shruti" in sys.argv:
                args.append("--fast-shruti")
            if shruti_review.ADAPTED:
                args.append("--ml-adapted")
            if shruti_review.ENCODER:
                args.append("--ml-encoder")
            if gpu and "--hybrid" in sys.argv:
                args.append("--hybrid")
            threading.Thread(target=warmup_pairs, daemon=True).start()
            worker = subprocess.Popen([str(runtime), str(ROOT / "live_asr.py"), *args], cwd=ROOT, stdin=subprocess.DEVNULL)
        if gpu:
            # Prepare the fallback during streaming startup, outside the HTTP loop.
            threading.Thread(target=warmup_review, daemon=True).start()
        if "--no-translation" not in sys.argv:
            translator.start(gpu)
        if "--demo-child" in sys.argv:
            # The demo launcher owns this child. Shut down all model workers
            # normally on pipe EOF, even if its console was closed.
            def watch_parent():
                sys.stdin.buffer.read(1)
                http.shutdown()
            threading.Thread(target=watch_parent, daemon=True).start()
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()
        voice.close()
        translator.close()
        if worker is not None and worker.poll() is None:
            worker.terminate()
            worker.wait()
