"""Transfer broad voiced pitch trends without forcing unvoiced sounds to a note."""

import numpy as np
import parselmouth as pm
from parselmouth.praat import call


def transfer_pitch(reference, generated, *, expressive=True):
    def pitch_of(sound):
        return sound.to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=450)

    def voiced(pitch):
        f = pitch.selected_array["frequency"]
        return np.flatnonzero(f), 12 * np.log2(f[f > 0])

    _, src = voiced(pitch_of(pm.Sound(reference, 16000)))
    snd = pm.Sound(generated, 24000)
    pitch = pitch_of(snd)
    indices, dst = voiced(pitch)
    if min(len(src), len(dst)) < 20 or abs(np.median(src) - np.median(dst)) > 6:
        return generated
    delta = (
        np.interp(np.linspace(0, 1, len(dst)), np.linspace(0, 1, len(src)), src) - dst
    )
    # Follow shorter inflections while keeping the original range limit.
    width, weight = (9, 0.93) if expressive else (13, 0.83)
    shift = np.convolve(
        np.pad(np.clip(delta, -5, 5), width // 2, mode="edge"),
        np.ones(width) / width,
        mode="valid",
    )
    shift = np.clip(shift * weight, -3.0, 3.0)
    if np.max(abs(shift)) < 0.5:
        return generated
    manipulation = call([snd, pitch], "To Manipulation")
    # Keep the original glottal pulses and replace only the target pitch tier.
    for index, hz in zip(indices, 2 ** ((dst + shift) / 12), strict=True):
        pitch.get_frame(int(index) + 1).as_array()["frequency"][0] = hz
    tier = call(pitch, "Down to PitchTier")
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0].copy()
