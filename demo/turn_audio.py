"""One caption, one translation and one playback for a complete Modal turn."""

import io
import json
import math
import re
import wave

import numpy as np
from spoken_time import spoken_hours

MEMORY = re.compile(
    r"\b(?:memory|ram|gpu|computer|laptop|graphics card|storage|data|ddr\d?|gigabytes?|megabytes?|\d*\s*[gm]b)\b",
    re.IGNORECASE,
)
REGULATOR = re.compile(
    r"\b(?:voltage|regulator|phases?|thermal|heatsink|cooling|power|motherboard|temperatures?)\b",
    re.IGNORECASE,
)
CAPACITY = re.compile(
    r"\b(?:more|less|enough|extra|available|free|reduce|increas\w*|gigabytes?|\d+ *gb|capacity|memory|requirements?|usage)\b",
    re.IGNORECASE,
)
NAMES = {"DRAM": "ഡി റാം", "VRAM": "വി റാം", "VRM": "വി ആർ എം"}


def memory_terms(text):
    if MEMORY.search(text) or CAPACITY.search(text):
        if MEMORY.search(text) and not re.search(
            r"\b(?:whisk[e]?y|drink|scotch)\b", text, re.IGNORECASE
        ):
            text = re.sub(r"\bd[ -]?ram\b", "DRAM", text, flags=re.IGNORECASE)
        if (
            CAPACITY.search(text)
            and not REGULATOR.search(text)
            and (
                MEMORY.search(text)
                or re.search(r"\b(?:usage|requirements?|gb|gigabytes?)\b", text, re.IGNORECASE)
            )
        ):
            text = re.sub(r"\b(?:vrm|viram|v ram)\b", "VRAM", text, flags=re.IGNORECASE)
    return re.sub(r"\bv[ -]?ram\b", "VRAM", text, flags=re.IGNORECASE)


def memory_caption(source, translation):
    # Recover only a term present in the source, including a Malayalam case suffix.
    for key, initial in (("DRAM", "ഡി"), ("VRAM", "വി")):
        if not re.search(rf"\b{key}\b", source):
            continue
        translation = re.sub(rf"{initial}[. ]*ആർ[. ]*എ[. ]*എം\.?", key, translation)
        translation = re.sub(rf"{initial}[- ]?റാം", key, translation)
    return translation


def pronounce(source, translation):
    translation = memory_caption(source, translation)
    return re.sub(
        r"(?<![a-zA-Z])(?:VRAM|DRAM|VRM)(?![a-zA-Z])",
        lambda m: NAMES[m[0].upper()],
        translation,
        flags=re.IGNORECASE,
    )


def split_words(text, count):
    """Balance by character length. Prefer punctuation near each boundary."""
    words = text.split()
    if len(words) < count:
        raise ValueError("Too few words for synthesis")
    ends = np.cumsum([len(word) + 1 for word in words])
    first = 0
    parts = []
    for i in range(1, count):
        goal = ends[-1] * i / count

        def score(j, goal=goal):
            distance = abs(ends[j - 1] - goal)
            return distance - (
                ends[-1] / count * 0.16
                if words[j - 1].endswith((",", ".", ";", "?", "!", "।"))
                else 0
            )

        stop = min(range(first + 1, len(words) - (count - i) + 1), key=score)
        parts.append(" ".join(words[first:stop]))
        first = stop
    return [*parts, " ".join(words[first:])]


def boundaries(samples, count):
    # Find a low-energy 40 ms interval close to each planned split, keeping
    # references under ten seconds even if there are no internal pauses.
    width = 160
    frames = samples[: len(samples) // width * width].reshape(-1, width)
    energy = np.convolve((frames**2).mean(axis=1), np.ones(4), mode="same")
    cuts = [0]
    for i in range(1, count):
        center = round(len(frames) * i / count)
        radius = min(55, len(frames) // (count * 6))
        start = center - radius
        cuts.append(
            (start + int(np.argmin(energy[start : center + radius + 1]))) * width
        )
    return [*cuts, len(samples)]


def render_turn(model, turn, samples, synthesize, expressive, *, exclude_ml_cue=False):
    text = turn["text"]
    translation = spoken_hours(turn["translation"])
    if turn["target"] == "ml":
        translation = pronounce(text, translation)
    count = max(
        math.ceil(len(samples) / 128000),
        math.ceil(max(len(text), len(translation)) / 380),
    )
    count = min(count, len(translation.split()))
    # If the translation is very short use a representative reference once.
    # Never repeat translated words just to fill a long input.
    refs = max(count, math.ceil(len(samples) / 128000))
    cuts = boundaries(samples, refs) if refs > 1 else [0, len(samples)]
    sources = split_words(text, refs) if len(text.split()) >= refs else [text] * refs
    targets = split_words(translation, count) if count > 1 else [translation]
    buffers = []
    for i, target in enumerate(targets):
        ref = samples[cuts[i] : cuts[i + 1]]
        part = dict(turn, text=sources[i], translation=target)
        if turn["target"] == "ml" and i == 0:
            part["translation"] = "... " + target
        packet = json.dumps(part, ensure_ascii=False).encode() + b"\n" + ref.tobytes()
        if exclude_ml_cue and turn["target"] == "ml" and i == 0:
            sound = synthesize(
                model, packet, expressive=expressive, exclude_ml_cue=True
            )
        else:
            sound = synthesize(model, packet, expressive=expressive)
        if count == 1:
            return sound
        with wave.open(io.BytesIO(sound)) as w:
            if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (24000, 2, 1):
                raise ValueError("Incompatible voice format")
            buffers.append(w.readframes(w.getnframes()))
    # DhVaani delivery fades each edge. Keep all speech samples, with a short
    # inter-word space, and send only after every part succeeded.
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", ""))
        w.writeframes(bytes(2 * 960).join(buffers))
    return out.getvalue()
