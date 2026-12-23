"""Optional offline, per-language second opinion. Never downloads at runtime."""
from importlib.util import find_spec
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np


ROOT = Path(__file__).parent / "shruti"
FILES = ("frontend.onnx", "encoder.onnx", "decoder.onnx", "shruti.json")
LOCK = Lock()
ADAPTED = False


def pack(code):
    return ROOT / ("ml-adapted" if code == "ml" and ADAPTED else code)


def enable_adaptation():
    """Opt in at startup only. Validate the local pack before accepting calls."""
    global ADAPTED
    if not all((ROOT / "ml-adapted" / name).is_file() for name in FILES):
        raise FileNotFoundError("Install the adapted Malayalam pack first (see docs/ml-adaptation.md)")
    ADAPTED = True
    load.cache_clear()
    try:
        if load("ml").languages[0] != "ml":
            raise ValueError("Expected a Malayalam Shruti pack")
    except Exception:
        ADAPTED = False
        load.cache_clear()
        raise


def available():
    if not find_spec("shruti_onnx"):
        return []
    return [code for code in ("ta", "ml", "hi")
            if all((pack(code) / name).is_file() for name in FILES)]


@lru_cache(maxsize=2)
def load(code):
    from shruti_onnx import Shruti
    return Shruti(pack(code), threads=2)


def recognize(samples, code):
    # Bound CPU and memory use across calls. Never queue a backlog of reviews.
    if code not in available() or not LOCK.acquire(blocking=False):
        return None
    try:
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-5:
            return ""
        audio = samples * min(128.0, 0.75 / peak)
        return load(code).transcribe(audio, beams=1)["text"].strip()
    except Exception:
        # An optional model failure must not interrupt the live decoder.
        return None
    finally:
        LOCK.release()
