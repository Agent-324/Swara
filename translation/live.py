"""Loopback-only Bodhan service. The browser owns a single turn of call context."""

import json
import re
import subprocess
import threading
from http.client import HTTPException
from urllib.request import urlopen

from translation.local import ROOT, TAGS, Bodhan

MODEL = ROOT / "bodhan/indic-translate-Q4_K_M.gguf"
SERVER = ROOT / "llama13/llama-server.exe"
SEPARATOR = "\n###\n"


def clean(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 800:
        raise ValueError("Invalid phrase")
    if any(token in value for token in ("<|", "|>", "###")):
        raise ValueError("Reserved prompt token")
    return " ".join(value.split())


def spoken(value):
    # A missing sentence ending can turn a statement into a question.
    text = clean(value)
    text = re.sub(r"(?<!\S)ஆகல(?=\s|[.,!?]|$)", "ஆகவில்லை", text)
    if text[-1] not in ".!?।…:;":
        text += "।" if re.search("[ऀ-ॿ]", text) else "."
    return text


def parse_turn(body):
    if not isinstance(body, dict) or body.get("target") not in tuple(TAGS):
        raise ValueError("Invalid request")
    target = body["target"]
    text = spoken(body.get("text"))
    prior = body.get("previous")
    if prior is None:
        return text, target, None
    if not isinstance(prior, dict) or prior.get("target") != target:
        raise ValueError("Invalid history")
    return text, target, (spoken(prior.get("text")), clean(prior.get("translation")))


def contextual(model, text, target, prior):
    # Prefill the previous answer so decoding begins at the new turn.
    if prior and sum(map(len, prior)) <= 400:
        source, answer = prior
        result = model.complete(source + SEPARATOR + text, target, answer + SEPARATOR)
        if (
            result
            and "###" not in result
            and not (text != source and result.startswith(answer))
        ):
            return result, True
    result = model.complete(text, target)
    if not result or "###" in result:
        raise ValueError("Empty or malformed translation")
    return result, False


def probe():
    try:
        with urlopen("http://127.0.0.1:8794/v1/models", timeout=0.5) as response:
            models = json.load(response)["data"]
        return any(
            item["id"].replace("\\", "/").split("/")[-1] == MODEL.name
            for item in models
        )
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
        return False


class LocalTranslation:
    def __init__(self, *, startup_seconds=90, timeout=8):
        self.startup_seconds = startup_seconds
        self.state = "missing"
        self.model = Bodhan(direct=True, timeout=timeout)
        self.process = None
        self.stopping = threading.Event()
        self.slots = threading.BoundedSemaphore(2)
        self.thread = None

    def start(self, gpu):
        self.state = "loading"
        self.thread = threading.Thread(target=self.prepare, args=(gpu,), daemon=True)
        self.thread.start()

    def prepare(self, gpu):
        try:
            if not probe():
                if not (SERVER.is_file() and MODEL.is_file()):
                    self.state = "missing"
                    return
                args = [
                    str(SERVER),
                    "-m",
                    str(MODEL),
                    "-c",
                    "2048",
                    "-np",
                    "1",
                    "--no-jinja",
                    "--chat-template",
                    "chatml",
                    "--skip-chat-parsing",
                    "-t",
                    "4",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8794",
                    "--no-webui",
                    "--no-warmup",
                    "--log-disable",
                ]
                # Single-turn requests can process a long prompt in smaller
                # batches. Keep the full context and model precision.
                if gpu:
                    args += ["--fit", "on", "--fit-target", "256", "-ub", "128"]
                else:
                    args += ["-ngl", "0"]
                self.process = subprocess.Popen(
                    args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                for _ in range(2 * self.startup_seconds):
                    if self.stopping.wait(0.5):
                        return
                    if self.process.poll() is not None:
                        raise OSError("Bodhan failed to start")
                    if probe():
                        break
                else:
                    raise TimeoutError()
            self.model.complete("Hello.", "hi")
            self.model.complete("നാളെ കാണാം.", "en")
            self.state = "ready"
            print("Bodhan ready on loopback", flush=True)
        except (
            OSError,
            HTTPException,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            self.state = "offline"
            print("Bodhan unavailable:", type(exc).__name__, flush=True)
            self.terminate()

    def terminate(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()

    def close(self):
        self.stopping.set()
        if self.thread:
            self.thread.join(timeout=1)
        self.terminate()

    def translate(self, body):
        try:
            turn = parse_turn(body)
        except ValueError:
            return 400, {"error": "Invalid translation request"}
        if self.state != "ready" or not self.slots.acquire(blocking=False):
            return 503, {"error": "Translation unavailable"}
        try:
            if not probe():
                raise OSError("Model unavailable")
            translated, used = contextual(self.model, *turn)
            return 200, {"translation": translated, "context": used}
        except (
            OSError,
            HTTPException,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            return 503, {"error": "Bodhan did not complete this turn"}
        finally:
            self.slots.release()
