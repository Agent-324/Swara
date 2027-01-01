"""Conservative, per-phrase delivery cues. No speech samples are spliced in."""

import re

import numpy as np

# Preserve an explicit hesitation at a phrase boundary. Never guess a missing
# word or interpolate across a language's different word order.
FILLER = re.compile(
    r"(?<!\S)(?:u+h+|u+m+|h+m{2,}|അം+|ഉം+|ഹ്മ്+|உம்|ம்+|हम्म|उम्म)(?=\s|[,….!?]|$)",
    re.IGNORECASE,
)


def spoken_text(source, translation, language):
    match = FILLER.search(source)
    if not match or FILLER.search(translation):
        return translation
    sound = {"en": "um", "ml": "ഉം", "ta": "உம்", "hi": "उम्म"}[language]
    if not source[: match.start()].strip():
        candidate = f"{sound}, {translation}"
    else:
        # An internal hesitation is only safe near a corresponding clause break.
        position = match.start() / len(source)
        breaks = [m.end() for m in re.finditer(r"[,;…।](?=\s+\S)", translation)]
        if not breaks:
            return translation
        i = min(breaks, key=lambda j: abs(j / len(translation) - position))
        if abs(i / len(translation) - position) > 0.15:
            return translation
        candidate = f"{translation[:i]} {sound},{translation[i:]}"
    return candidate if len(candidate) <= 512 else translation


def _levels(signal, width):
    frames = signal[: len(signal) // width * width].reshape(-1, width)
    return np.sqrt(np.mean(frames**2, axis=1))


def _gaps(level, threshold, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, level < threshold, False]))
    return [
        (int(a), int(b))
        for a, b in edges.reshape(-1, 2)
        if b - a >= minimum
        and a >= 10
        and b <= len(level) - 10
        and level[a - 10 : a].max() > threshold * 3
        and level[b : b + 10].max() > threshold * 3
    ]


def _breath(quiet, scale, count):
    """Estimate a shaped, unvoiced inhale bounded by relative quiet.

    Reject stationary hiss, tones, short consonants and strong events. Keep
    only coarse energy and spectral envelopes, never phase or raw audio.
    """
    if len(quiet) < 2240 or count < 2400:
        return None
    level = _levels(quiet, 160)
    peak = level.max()
    if not 0.012 * scale < peak < 0.10 * scale:
        return None
    if max(level[:2].mean(), level[-2:].mean()) > peak * 0.4:
        return None
    frames = quiet[: len(quiet) // 320 * 320].reshape(-1, 320)
    power = abs(np.fft.rfft(frames * np.hanning(320))) ** 2
    active = power[power.sum(axis=1) > power.sum(axis=1).max() * 0.13]
    if len(active) < 4:
        return None
    spectrum = active.mean(axis=0)
    total = spectrum.sum()
    if spectrum[:7].sum() > total * 0.18 or spectrum[100:].sum() > total * 0.45:
        return None
    if spectrum.max() > total * 0.12:
        return None
    # Eight broad 1 kHz bands cannot replay the caller's words.
    bands = np.sqrt(spectrum[1:].reshape(8, 20).mean(axis=1))
    hz = np.fft.rfftfreq(count, 1 / 24000)
    gain = np.interp(hz, np.arange(500, 8001, 1000), bands, right=0)
    gain *= np.clip((hz - 150) / 350, 0, 1)
    noise = np.random.default_rng(count).standard_normal(count)
    air = np.fft.irfft(np.fft.rfft(noise) * gain, n=count)
    envelope = np.interp(
        np.linspace(0, len(level) - 1, count), np.arange(len(level)), level
    )
    return air / (air.std() + 1e-9) * (envelope / scale) * np.hanning(count) ** 0.3


def restore_spaces(reference, generated):
    """Align internal pauses to nearby existing low-energy breaks, in 10 ms units."""
    src, dst = _levels(reference, 160), _levels(generated, 240)
    if min(len(src), len(dst)) < 32:
        return generated
    speech, voice = np.percentile(src, 93), np.percentile(dst, 93)
    if min(speech, voice) < 1e-6:
        return generated
    pauses = _gaps(src, speech * 0.10, 11)
    slots = _gaps(dst, voice * 0.065, 3)
    budget = min(18, len(dst) // 9, 1000 - len(dst) - 1)
    matches = []
    for a, b in pauses:
        if not slots or budget < 0:
            break
        expected = (a + b) * 0.5 * len(dst) / len(src)
        i, j = min(slots, key=lambda pair: abs(sum(pair) / 2 - expected))
        if abs((i + j) / 2 - expected) > min(22, len(dst) * 0.10):
            continue
        slots = [(l, r) for l, r in slots if l >= j]
        extra = min(max(0, b - a - (j - i)), budget)
        budget -= extra
        matches.append((i * 240, j * 240, extra * 240, reference[a * 160 : b * 160]))
    for left, right, extra, quiet in reversed(matches):
        gap = generated[left:right].copy()
        if extra:
            mid = len(gap) // 2
            fade = np.linspace(1, 0, 120)
            gap[mid - 120 : mid] *= fade
            gap[mid : mid + 120] *= fade[::-1]
            gap = np.concatenate(
                (gap[:mid], np.zeros(extra, dtype=gap.dtype), gap[mid:])
            )
        air = _breath(quiet, speech, len(gap))
        if air is not None:
            gap += np.clip(air * voice * 0.7, -0.025, 0.025)
        if extra or air is not None:
            generated = np.concatenate((generated[:left], gap, generated[right:]))
    return generated
