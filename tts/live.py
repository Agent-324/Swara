"""One local DhVaani instance. Only framed WAV bytes leave the worker."""

import io
import struct
import sys
import unicodedata
import wave
from contextlib import redirect_stdout
from functools import lru_cache

import numpy as np

from .service import unpack


def trim(x):
    # Relative threshold preserves soft voices. Keep consonants at both edges.
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    energy = (frames**2).mean(axis=1)
    active = np.flatnonzero(energy > energy.max() * 0.0005)
    if not active.size:
        raise ValueError("Silent reference")
    return x[max(0, active[0] - 6) * 160 : (active[-1] + 7) * 160]


def contour(x, rate, expressive=True):
    # Low-rate loudness changes can transfer across scripts without mapping
    # individual consonants or imposing hard silence on a different language.
    width = rate // 50
    power = (x[: len(x) // width * width].reshape(-1, width) ** 2).mean(axis=1)
    if expressive:
        # Smooth in dB so a single loud consonant cannot mask softer neighbours.
        db = 10 * np.log10(1e-8 + power)
        smooth = np.convolve(np.pad(db, 3, mode="edge"), EMPHASIS, mode="valid")
        return smooth - np.median(smooth)
    rms = np.sqrt(1e-10 + power)
    envelope = np.convolve(np.pad(rms, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    return 20 * np.log10(envelope / np.maximum(np.median(envelope), 1e-6))


EMPHASIS = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
EMPHASIS /= EMPHASIS.sum()


def shape(ref, generated, expressive=True):
    source = contour(ref, 16000, expressive)
    dest = contour(generated, 24000, expressive)
    at = np.linspace(0, 1, len(dest))
    guide = np.interp(at, np.linspace(0, 1, len(source)), source)
    db = np.clip((0.4 if expressive else 0.6) * (guide - dest), -4, 4)
    x = generated * 10 ** (np.interp(np.linspace(0, 1, len(generated)), at, db) / 20)
    ramp = np.linspace(0, 1, 120)
    x[:120] *= ramp
    x[-120:] *= ramp[::-1]
    return x / max(1, np.max(np.abs(x)))


def target_seconds(seconds, text, language):
    # The tokenizer counts Unicode code points, including dependent vowel signs.
    # Keep the source pace unless the translated script would be too dense.
    if language == "ml":
        # Leave space for vowel signs and endings, bounded to avoid runaway lag.
        return max(0.45, seconds, min(seconds * 1.65, len(text.strip()) / 13, 10.0))
    rate = {"ta": 21, "hi": 18, "en": 21}[language]
    return max(0.45, seconds, min(seconds * 1.6, len(text.strip()) / rate, 10.0))


def trim_lead(y):
    # Remove only sustained, near-silent padding. Keep 30 ms before onset.
    blocks = y[: len(y) // 120 * 120].reshape(-1, 120)
    active = np.flatnonzero((blocks**2).mean(axis=1) > 0.0015**2)
    skip = min(50, max(0, active[0] - 6)) if active.size else 0
    return y[skip * 120 :]


@lru_cache(maxsize=1)
def resampler():
    import torch
    import torchaudio

    # Match functional.resample on float32 PCM, including kernel precision.
    return torchaudio.transforms.Resample(16000, 24000, dtype=torch.float32)


def deliver(reference, generated, *, target, expressive=False):
    from .delivery import transfer_pitch

    x = trim(reference)
    try:
        adjusted = transfer_pitch(x, generated, expressive=expressive)
        if np.isfinite(adjusted).all():
            generated = adjusted
    except (RuntimeError, ValueError):
        pass
    y = trim_lead(generated)
    if expressive:
        from .performance import restore_spaces

        # Endpoint detection appends silence. Do not map it over final syllables.
        y = restore_spaces(x, y)
        reference = x
    # Short syllables in the Malayalam renders were clearer with the
    # longer RMS envelope. Retain the faster pitch tracker in every language.
    return shape(reference, y, expressive and target != "ml")


def malayalam_duration(seconds, spoken, baseline):
    """Bound the discount for Malayalam dependent signs. Never speed up audio."""
    normalized = unicodedata.normalize("NFC", spoken.strip())
    if seconds < 3.5 or baseline <= seconds or not normalized:
        return baseline
    # Protect names, numbers, hesitation and switch points. Short exclamations
    # have little timing slack. Only a part of each combining mark is discounted.
    if any(c.isalnum() and not ("അ" <= c <= "ൿ") for c in normalized):
        return baseline
    if any(c.isdigit() or c in "…!?" for c in normalized) or "..." in normalized:
        return baseline
    marks = sum(unicodedata.category(c).startswith("M") for c in normalized)
    if not marks:
        return baseline
    estimate = (len(normalized) - 0.18 * marks) / 13
    return min(baseline, max(seconds, baseline * 0.94, estimate))


def prompt_timing(
    data, source_seconds, expressive, *, exclude_ml_cue=False, adaptive_ml=False
):
    """Keep DhVaani's prompt intact when comparing duration estimates."""
    prompt = data["translation"]
    timing = prompt
    if (exclude_ml_cue or adaptive_ml) and data["target"] == "ml":
        timing = prompt.removeprefix("... ")
    if expressive:
        from .performance import spoken_text

        same = timing == prompt
        prompt = spoken_text(data["text"], prompt, data["target"])
        timing = prompt if same else spoken_text(data["text"], timing, data["target"])
    if adaptive_ml and data["target"] == "ml":
        from .performance import FILLER

        baseline = target_seconds(source_seconds, prompt, "ml")
        if FILLER.search(data["text"]) or FILLER.search(timing):
            return prompt, baseline
        return prompt, malayalam_duration(source_seconds, timing, baseline)
    return prompt, target_seconds(source_seconds, timing, data["target"])


def synthesize(
    model,
    packet,
    *,
    expressive=False,
    cached=True,
    exclude_ml_cue=False,
    adaptive_ml=False,
):
    import torch
    import torchaudio

    data, reference = unpack(packet)
    x = trim(reference)
    if len(x) < 3200:
        raise ValueError("Too short")
    waveform = torch.from_numpy(x.copy())
    ref = (
        resampler()(waveform)
        if cached
        else torchaudio.functional.resample(waveform, 16000, 24000)
    )
    text, seconds = prompt_timing(
        data,
        len(x) / 16000,
        expressive,
        exclude_ml_cue=exclude_ml_cue,
        adaptive_ml=adaptive_ml,
    )
    model.net.forward_text_inference_gt_duration.separate = data["target"] == "ml"
    bank = getattr(model, "decoder_weights", None)
    if bank is not None:
        bank.use("ml" if data["target"] == "ml" else "other")
    y = model.speak(ref, data["text"], text, 8, seconds)
    y = deliver(reference, y, target=data["target"], expressive=expressive)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes((y * 32767).astype("<i2").tobytes())
    return out.getvalue()


def main(pipe):
    import torch

    from .engines import Cloner
    from .fast_decoder import TextCondition, accelerate

    device = sys.argv[1]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Cloner("dh", device)
    warm = torch.sin(torch.arange(48000) * 0.05)
    graph = device == "cuda" and "--eager" not in sys.argv
    model.net.forward_text_inference_gt_duration = TextCondition(model.net, graph)
    cached = "--base" not in sys.argv
    expressive = cached and (
        "--expressive" in sys.argv or "--experimental-ml" in sys.argv
    )
    if cached:
        from .sampler import VoiceSampler

        model.net.solver.sample = VoiceSampler(model.net.solver, device)
    if graph:
        solver = model.net.solver.model
        original = solver.model_func
        try:
            accelerate(model.net)
            # Capture both workspaces before playback is offered to the listener.
            model.speak(warm, "Can you hear me?", "Yes I can.", 8, 2.0)
            model.speak(warm.repeat(2), "Can you hear me?", "Yes I can.", 8, 4.0)
        except RuntimeError:
            solver.model_func = original
            model.net.forward_text_inference_gt_duration = TextCondition(
                model.net, False
            )
            torch.cuda.empty_cache()
    if expressive and "--experimental-ml" in sys.argv:
        from .pronunciation import configure

        configure(model)
    if cached and ("--decoder" in sys.argv or "--decoder=strong" in sys.argv):
        from .decoder import configure

        configure(model, strong="--decoder=strong" in sys.argv)
    # Exercise resampling, pitch extraction and WAV encoding before the first
    # caller. The synthetic calibration signal never reaches playback.
    calibration = (np.sin(np.arange(48000) * 0.075) * 0.1).astype("<f4")
    synthesize(
        model,
        b'{"text":"Can you hear me?","translation":"Yes I can.","target":"en"}\n'
        + calibration.tobytes(),
        expressive=expressive,
        cached=cached,
    )
    pipe.write(b"READY")
    pipe.flush()
    stream = sys.stdin.buffer
    while header := stream.read(4):
        (size,) = struct.unpack("<I", header)
        packet = stream.read(size)
        try:
            result = synthesize(model, packet, expressive=expressive, cached=cached)
        except (RuntimeError, ValueError, IndexError, AssertionError):
            result = b""
        pipe.write(struct.pack("<I", len(result)) + result)
        pipe.flush()
        del packet, result


if __name__ == "__main__":
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        main(output)
