"""Select a local bilingual pack per phrase, without using the reference language."""

import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

import numpy as np

from code_mix import LATIN, NATIVE, written_languages
from mixed_transcript import consonants


def route(language, draft, hint=None):
    if language != "auto":
        return language if language in NATIVE else None
    scripts = set(written_languages(draft)) & NATIVE.keys()
    if len(scripts) > 1:
        return None
    if hint and hint[0] in NATIVE:
        return hint[0] if not scripts or hint[0] in scripts else None
    if scripts:
        code = next(iter(scripts))
        if len(re.findall(NATIVE[code], draft)) >= 3:
            return code
    return None


def letters(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFC", text.casefold())
        if unicodedata.category(c)[0] in "LMN"
    )


def opening(text):
    return next((key for word in text.split() if (key := letters(word))), "")


def accept(base, alternate, code):
    """Require agreement. A specialist cannot delete a switch or change a number."""
    if not base or not alternate or code not in NATIVE or opening(base) != opening(alternate):
        return False
    scripts = set(written_languages(base))
    if (
        code not in scripts
        or len(scripts & NATIVE.keys()) > 1
        or re.findall(r"\d+", base) != re.findall(r"\d+", alternate)
    ):
        return False
    predicted = set(written_languages(alternate))
    if code not in predicted or predicted - {code, "en"}:
        return False
    # Require all previous English words in sequence, including repetitions.
    new = iter(LATIN.findall(alternate.lower()))
    if any(word not in new for word in LATIN.findall(base.lower())):
        return False
    a, b = letters(base), letters(alternate)
    if a == b or not 0.65 * len(a) <= len(b) <= 1.55 * len(a):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.52


def combine(base, alternate, code):
    """Merge local disagreements between matching words, never two unrelated captions."""
    if not base or not alternate or code not in NATIVE or base == alternate:
        return base
    if max(len(base), len(alternate)) > 768:
        return base
    if accept(base, alternate, code):
        return alternate
    scripts = set(written_languages(base))
    predicted = set(written_languages(alternate))
    if (
        scripts & NATIVE.keys() != {code}
        or code not in predicted
        or predicted - {code, "en"}
        or re.findall(r"\d+", base) != re.findall(r"\d+", alternate)
    ):
        return base
    left, right = base.split(), alternate.split()
    if max(len(left), len(right)) > 80 or min(len(left), len(right)) < 2:
        return base
    a, b = list(map(letters, left)), list(map(letters, right))
    alignment = SequenceMatcher(None, a, b, autojunk=False)
    if not any(size and a[i] for i, _, size in alignment.get_matching_blocks()):
        return base
    output = []
    for op, i, j, k, end in alignment.get_opcodes():
        if op != "replace":
            output.extend(left[i:j])
            continue
        old, new = left[i:j], right[k:end]
        # Avoid shifting the opening or matching one token to a different
        # position if an initial word was inserted or omitted.
        if i == 0 and len(old) != len(new):
            output.extend(old)
        elif i > 0 and safe_span(old, new):
            output.extend(new)
        elif len(old) == len(new):
            for offset, (x, y) in enumerate(zip(old, new)):
                output.append(y if i + offset and safe_span([x], [y]) else x)
        else:
            output.extend(old)
    merged = " ".join(output)
    return merged if accept(base, merged, code) else base


def sound_key(word):
    # Compare ASR spellings only. A key is never used as displayed text.
    word = re.sub("c(?=[klr])", "k", word.casefold()).replace("റ്റ", "ട")
    return consonants(word).replace("f", "p").rstrip("y")


def safe_span(old, new):
    if not old or not new or max(len(old), len(new)) > 6:
        return False
    before, after = " ".join(old), " ".join(new)
    if re.search(r"\d", before + after) or LATIN.search(before):
        return False
    if LATIN.search(after):
        # Require some phonetic support for a new switch written in Latin.
        # Match each switch to a separate source word in order.
        sounds = iter(sound_key(word) for word in old)
        for word in LATIN.findall(after):
            key = sound_key(word)
            if len(key) < 2 or not any(
                s == key or (len(key) >= 3 and s.startswith(key)) for s in sounds
            ):
                return False
        return True
    return SequenceMatcher(None, letters(before), letters(after), autojunk=False).ratio() >= 0.43


class ReviewPool:
    """Never queue work behind a busy recognizer. Each result belongs to one pause."""

    def __init__(self, recognize, installed, *, interruptible=False):
        self.interruptible = interruptible
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.recognize = recognize
        self.installed = set(installed) & NATIVE.keys()
        self.slot = threading.BoundedSemaphore(1)

    def submit(self, code, blocks):
        if code not in self.installed or not self.slot.acquire(blocking=False):
            return None
        try:
            args = (np.concatenate(blocks), code)
            if self.interruptible:
                stop = threading.Event()
                job = self.executor.submit(self.recognize, *args, stop)
                job.stop_review = stop
            else:
                job = self.executor.submit(self.recognize, *args)
        except (RuntimeError, ValueError, TypeError, MemoryError):
            self.slot.release()
            return None
        job.add_done_callback(lambda _: self.slot.release())
        return job


class PauseReview:
    """Use the existing silence window. Never hold a final for the second pass."""

    def __init__(self, pool, language, *, anticipate=False):
        self.anticipate = anticipate
        self.pool = pool
        self.language = language
        self.blocks = []
        self.code = self.job = None
        self.paused = False
        self.level = 0.0
        self.speculative = False
        self.speech_end = 0
        self.strong = False

    def feed(self, samples, quiet, final, draft, hint, *, measurement=None):
        if not quiet:
            self.cancel()
        if len(self.blocks) >= 375:
            return
        if measurement is not None and quiet and not self.paused:
            from routing import choose_pair
            selected, strong = choose_pair(self.language, draft, hint, measurement)
        else:
            selected = route(self.language, draft, hint) if quiet and not self.paused else None
            strong = False
        if self.anticipate and quiet and not self.paused:
            # Revalidate the route with the last Gama draft before accepting a preview.
            if self.speculative and self.code != selected:
                self.cancel()
            self.speculative = False
            if self.job is not None:
                self.paused = True
                self.strong = strong
        if quiet and not self.paused and not final and self.speech_end >= 5:
            self.code, self.strong = selected, strong
            self.job = self.pool.submit(self.code, self.blocks[:self.speech_end])
            self.paused = self.job is not None or not self.anticipate
        self.blocks.append(samples)
        if not quiet:
            self.speech_end = len(self.blocks)
        if self.anticipate and not quiet and not final:
            self.level = max(self.level * 0.97, float(np.max(np.abs(samples))))
            # Capture the entire packet, including any final consonant. Another
            # speech packet always invalidates this job, even if it finished.
            if (len(self.blocks) >= 5 and self.level > 0.001 and
                    np.max(np.abs(samples[-240:])) < self.level * 0.035):
                self.code = route(self.language, draft, hint)
                if self.code:
                    self.job = self.pool.submit(self.code, self.blocks)
                    self.speculative = self.job is not None

    def cancel(self):
        if self.job is not None:
            if hasattr(self.job, "stop_review"):
                self.job.stop_review.set()
            self.job.cancel()
        self.speculative = False
        self.strong = False
        self.job = self.code = None
        self.paused = False

    def result(self):
        if self.speculative or self.job is None or not self.job.done() or self.job.cancelled() or self.job.exception():
            return None
        return self.job.result()
