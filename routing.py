"""Use already available encoder states and token scores. Never wait for a model."""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from automatic_review import opening, route
from code_mix import NATIVE, written_languages


class LanguageProbe:
    def __init__(self):
        with np.load(
            Path(__file__).parent / "gama" / "language.npz", allow_pickle=False
        ) as data:
            self.w = data["w"]
            self.b = float(data["b"])
        if (
            self.w.shape != (2048,)
            or not np.isfinite(self.w).all()
            or not math.isfinite(self.b)
        ):
            raise ValueError("Bad Gama language probe")

    def measure(self, stream):
        import torch

        with torch.inference_mode():
            if not stream.encoded:
                return None
            states = torch.cat(stream.encoded, dim=1)[0, 6:80].float()
            if len(states) < 10:
                return None
            deviation, mean = torch.std_mean(states, dim=0, correction=0)
            confidence = (
                torch.stack(stream.log_probs).mean()
                if stream.log_probs
                else mean.new_tensor(float("-inf"))
            )
            result = torch.cat((mean, deviation, confidence.reshape(1))).cpu().numpy()
            return float(result[:-1] @ self.w + self.b), float(result[-1])


def evidence(job):
    if job is None or not job.done() or job.cancelled() or job.exception():
        return None
    return job.result()


def choose_pair(language, draft, hint, measurement):
    original = route(language, draft, hint)
    if language != "auto" or measurement is None:
        return original, False
    margin = measurement[0]
    native = set(written_languages(draft)) & NATIVE.keys()
    if (
        not native
        or len(native) > 1
        or re.search("[ऀ-ॿ]", draft)
        or not math.isfinite(margin)
    ):
        return original, False
    predicted = "ta" if margin > 0 else "ml"
    if abs(margin) >= 0.50:
        return predicted, True
    if abs(margin) >= 0.30 and predicted in native:
        return predicted, False
    return original, False


def prefer_gama(gama, shruti, drafts, measurement):
    """Separate confidence cutoffs since the two tokenizers have different scales."""
    s = getattr(shruti, "confidence", None)
    if not gama or s is None or measurement is None:
        return False
    g = measurement[1]
    if not math.isfinite(s):
        return True
    if not math.isfinite(g):
        return False
    if s < -0.55 and g > -0.32:
        return True
    recent = list(drafts)[-2:]
    if len(recent) < 2:
        return False

    def latin(t):
        return Counter(re.findall("[a-z]{2,}", t.lower()))

    consensus = latin(gama) & latin(recent[0]) & latin(recent[1])
    lost = consensus - latin(shruti)
    stable = opening(gama) and all(opening(t) == opening(gama) for t in recent)
    if lost and g > -0.24 and s < -0.10:
        return True
    return bool(stable and opening(gama) != opening(shruti) and g > -0.16 and s < -0.2)
