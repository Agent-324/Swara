"""Lossless compression between Swara and Modal. Leave playback WAV-compatible."""

import io
import sys
import wave
from pathlib import Path

import numpy as np

if sys.platform == "win32":
    sys.path.append(str(Path(__file__).resolve().parents[1] / ".asr-panel/deps"))
try:
    import soundfile
except (ImportError, OSError):
    soundfile = None


def compress(pcm, rate):
    if soundfile is None:
        return pcm
    out = io.BytesIO()
    soundfile.write(
        out, np.frombuffer(pcm, "<i2"), rate, format="FLAC", subtype="PCM_16"
    )
    return out.getvalue()


def decompress(data, rate, limit):
    with soundfile.SoundFile(io.BytesIO(data)) as inp:
        if (
            inp.format != "FLAC"
            or inp.channels != 1
            or inp.samplerate != rate
            or inp.subtype != "PCM_16"
            or not 0 < len(inp) <= rate * limit
        ):
            raise ValueError("Invalid compressed audio")
        samples = inp.read(len(inp), dtype="int16")
        if len(samples) != len(inp):
            raise ValueError("Incomplete audio")
        return samples.astype("<i2", copy=False).tobytes()


def encode_voice(data):
    with wave.open(io.BytesIO(data)) as inp:
        if (inp.getframerate(), inp.getsampwidth(), inp.getnchannels()) != (
            24000,
            2,
            1,
        ):
            raise ValueError("Invalid voice")
        if soundfile is None:
            return data
        return compress(inp.readframes(inp.getnframes()), 24000)


def decode_voice(data):
    out = io.BytesIO()
    with wave.open(out, "wb") as dest:
        dest.setparams((1, 2, 24000, 0, "NONE", ""))
        dest.writeframes(decompress(data, 24000, 90))
    return out.getvalue()
