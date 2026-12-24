"""Optional offline, per-language second opinion. Never downloads at runtime."""
import hashlib
from importlib.util import find_spec
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np


ROOT = Path(__file__).parent / "shruti"
FILES = ("frontend.onnx", "encoder.onnx", "decoder.onnx", "shruti.json")
LOCK = Lock()
ADAPTED = False
ENCODER = False
FAST = False


def pack(code):
    if code == "ml" and ENCODER:
        return ROOT / "ml-encoder"
    return ROOT / ("ml-adapted" if code == "ml" and ADAPTED else code)


def configure_server(args):
    """Apply the preferred pack only on normal server startup, never in benchmarks."""
    if not {"--ml-base", "--ml-adapted", "--ml-encoder"}.intersection(args):
        folder = ROOT / "ml-encoder"
        if all((folder / name).is_file() for name in FILES):
            try:
                enable_adaptation(encoder=True)
            except Exception as error:
                # enable_adaptation resets its flags and cache on validation failure.
                print("Optional Malayalam encoder unavailable:", type(error).__name__)
    configure(args)


def configure(args):
    global FAST
    decoder, encoder = "--ml-adapted" in args, "--ml-encoder" in args
    if decoder and encoder:
        raise ValueError("Choose one Malayalam pack at a time")
    FAST = "--fast-shruti" in args
    if decoder or encoder:
        enable_adaptation(encoder=encoder)
    if FAST:
        # Validate both language packs before advertising the fast path.
        for code in ("ta", "ml"):
            load(code)


def enable_adaptation(*, encoder=False):
    """Opt in at startup only. Validate the local pack before accepting calls."""
    global ADAPTED, ENCODER
    folder = ROOT / ("ml-encoder" if encoder else "ml-adapted")
    if not all((folder / name).is_file() for name in FILES):
        raise FileNotFoundError(f"Install the local pack first in {folder}")
    ADAPTED, ENCODER = not encoder, encoder
    load.cache_clear()
    try:
        if load("ml").languages[0] != "ml":
            raise ValueError("Expected a Malayalam Shruti pack")
    except Exception:
        ADAPTED = ENCODER = False
        load.cache_clear()
        raise


def available():
    if not find_spec("shruti_onnx"):
        return []
    return [code for code in ("ta", "ml", "hi")
            if all((pack(code) / name).is_file() for name in FILES)]


@lru_cache(maxsize=3)
def load(code):
    from shruti_onnx import Shruti
    folder = pack(code)
    model = Shruti(folder, threads=2)
    if code in ("ml","ta") and FAST:
        install_fast_decoder(model, folder)
    return model


def install_fast_decoder(model, folder):
    import onnxruntime as ort
    if ort.__version__ != "1.32.0":
        raise RuntimeError("Rebuild the mixer for the installed ONNX Runtime")
    if (folder / "single.sha256").read_text() != hashlib.sha256((folder / "decoder.onnx").read_bytes()).hexdigest():
        raise ValueError("Rebuild the single-step graph for this pack")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    options.register_custom_ops_library(str(ROOT / "mix.dll"))
    for name in ("batch", "new"):
        options.add_free_dimension_override_by_name(name, 1)
    model.decoder = ort.InferenceSession(str(folder / "single.onnx"), options, providers=["CPUExecutionProvider"])


class ScoredText(str):
    """A normal transcript with its mean greedy token log probability."""

    def __new__(cls, text, confidence):
        obj = super().__new__(cls, text)
        obj.confidence = confidence
        return obj


def recognize(samples, code, stop=None, *, scored=False):
    # Bound CPU and memory use across calls. Never queue a backlog of reviews.
    if code not in available() or not LOCK.acquire(blocking=False):
        return None
    try:
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-5:
            return ""
        audio = samples * min(128.0, 0.75 / peak)
        model = load(code)
        if stop is None and not scored:
            return model.transcribe(audio, beams=1)["text"].strip()
        # Keep the cached model immutable. Each pause owns its cancellation flag.
        from copy import copy
        local = copy(model)

        scores = []
        first = True

        def step(*args):
            nonlocal first
            if stop is not None and stop.is_set():
                raise InterruptedError
            logits, state = model.step(*args)
            if scored and not first:
                # The first step predicts the language tag. Exclude it and EOS.
                values = logits[0, :model.text]
                top = values.argmax()
                if top != model.eos:
                    scores.append(-float(np.log(np.exp(values-values[top]).sum())))
            first = False
            return logits, state

        local.step = step
        text = local.transcribe(audio, beams=1)["text"].strip()
        return ScoredText(text, sum(scores)/len(scores)) if scores else text
    except Exception:
        # An optional model failure must not interrupt the live decoder.
        return None
    finally:
        LOCK.release()
