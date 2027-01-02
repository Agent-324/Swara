"""Decide which source frames can be spoken. All offsets are in 80 ms packets."""

import asyncio
import time
import unicodedata
from dataclasses import dataclass, field

import numpy as np

FRAME = 1280
PAIR = {"en", "ml"}
# A closed-class continuation or unfinished quantity needs more right context.
OPEN_EN = set(
    """a an the and or but if when because as although that which while who where to
    of on at for from into with by in about until before after between my our
    his her their this these more than going very should could would can will
    might must have has had do did is was are were not no never don't didn't
    isn't wasn't without""".split()  # noqa: SIM905
)
JOIN_EN = set(
    """and then but so my our next however because when after we i they he she it
    this now today tomorrow yesterday finally""".split()  # noqa: SIM905
)
OPEN_ML = set(
    """ഒരു ഈ ആ എന്റെ നമ്മുടെ അവന്റെ അവളുടെ ഞാൻ ഞങ്ങൾ നിങ്ങൾ ഇത് അത് പിന്നെ പക്ഷേ
    എന്നാൽ അല്ലെങ്കിൽ കാരണം ഇന്ന് നാളെ വരെ കൂടുതൽ വളരെ""".split()  # noqa: SIM905
)
FINISH_ML = (
    "ന്നു",
    "യാണ്",
    "യിരുന്നു",
    "ആണ്",
    "ട്ടു",
    "ട്ടുണ്ട്",
    "ഉണ്ട്",
    "ല്ല",
    "ല്ലേ",
    "ണം",
    "ട്ടെ",
    "യി",
    "ാം",
    "ങ്ങി",
    "ത്തി",
    "ിച്ചു",
    "ത്തു",
    "ച്ചു",
    "യില്ല",
    "ുക",
    "ുമായി",
    "ട്ടില്ല",
    "ണ്ടു",
    "ണ്ട്",
)
JOIN_ML = set(
    """പിന്നെ പിന്നീട് എന്നാൽ പക്ഷേ അടുത്ത അതിനുശേഷം ഞങ്ങൾ ഞാൻ ഇന്ന് നാളെ അത് ഈ ഇനി
    അപ്പോൾ അതുകൊണ്ട്""".split()  # noqa: SIM905
)


# Older and newer recognizers may encode the same Malayalam chillu
# consonant with a virama + joiner or a single code point. Compare
# equivalent spellings only. Preserve the original caption for synthesis.
CHILLU = tuple(zip("ണനരലളക", "ൺൻർൽൾൿ", strict=True))


def words(text):
    if "\u200d" in text:
        for consonant, letter in CHILLU:
            text = text.replace(consonant + "്\u200d", letter)
    return [
        s
        for word in unicodedata.normalize("NFC", text).casefold().split()
        if (s := word.strip(" .,:;!?।…\"'“”"))
    ]


def stable_prefix(left, expanded, language, quiet):
    """Two independent ASR views must agree, including the last emitted word."""
    a, b = words(left), words(expanded)
    if len(a) < (4 if language == "en" else 3) or b[: len(a)] != a or len(b) == len(a):
        return False
    tail = a[-1]
    right = b[len(a) :]
    if any(c.isdigit() for c in tail) or right[0] in {"not", "never", "അല്ല", "ഇല്ല"}:
        return False
    if language == "en":
        if tail in OPEN_EN or tail in {
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "twenty",
            "hundred",
            "thousand",
            "new",
            "mr",
            "dr",
        }:
            return False
        if a[0] in {
            "if",
            "when",
            "unless",
            "although",
            "while",
            "because",
            "until",
            "before",
            "after",
        }:
            return False
        if right[0] in {
            "that",
            "which",
            "who",
            "of",
            "to",
            "than",
            "or",
            "unless",
            "except",
        }:
            return False
        boundary = expanded.split()[len(a) - 1].endswith((".", "?", "!", ","))
        return quiet >= 160 or (quiet >= 90 and (right[0] in JOIN_EN or boundary))
    if tail in OPEN_ML or tail.endswith(
        ("ങ്കിൽ", "എന്ന", "എന്ന്", "െന്ന്", "ാമെന്ന്", "പ്പോൾ", "യുടെ", "ായ", "ുള്ള")
    ):
        return False
    # Keep reported speech and dependent clauses pending. A confirmed
    # completed verb plus a recognized transition can end a short Malayalam phrase.
    if right[0] in {"എന്ന്", "എന്നു", "എന്ന", "എങ്കിൽ", "എങ്കിലും"}:
        return False
    if (
        quiet >= 100
        and right[0] in JOIN_ML
        and tail.endswith(
            ("ആക്കി", "ിയാക്കി", "മാക്കി", "വച്ചു", "ചെയ്തു", "നൽകി", "എഴുതി", "പറഞ്ഞു")
        )
    ):
        return True
    return (tail.endswith(FINISH_ML) and quiet >= 60) or (
        quiet >= 160 and right[0] in JOIN_ML
    )


def candidates(pcm):
    """Locate real acoustic dips near packet boundaries, with speech on both sides."""
    x = np.frombuffer(pcm, "<i2").astype("float32")
    power = np.mean(x.reshape(-1, 160) ** 2, axis=1)
    floor = max(4, float(np.percentile(power, 90)) * 0.002)
    quiet = power < floor
    spans = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    result = []
    for a, b in spans:
        if a < 160 or b > len(power) - 48 or b - a < 6:
            continue
        middle = int((a + b + 8) // 16)
        if a <= middle * 8 <= b:
            result.append((middle, int(b - a) * 10))
    return sorted(result, key=lambda p: (-min(p[1], 250), p[0]))


def choose(engine, samples, source, cuts):
    """Return a tentative draft or a verified prefix. No speech from a draft."""
    full = engine.transcribe(samples, source)
    for frames, quiet in cuts[:2]:
        if not 20 <= frames <= len(samples) // FRAME - 6:
            continue
        left = engine.transcribe(samples[: frames * FRAME], source)
        if stable_prefix(left, full, source, quiet):
            return frames, left
    return 0, full


def translate(engine, text, source, target, previous):
    from turn_audio import memory_caption, memory_terms

    if source == "en":
        text = memory_terms(text)
    turn = {"target": target, "text": text}
    # Prefill the last translation only for an actual continuation.
    if previous:
        status, reply = engine.mt.translate(dict(turn, previous=previous))
        if status == 200:
            turn["translation"] = reply["translation"]
    if "translation" not in turn:
        turn = engine.translate(text, target)
    if target == "ml":
        turn["translation"] = memory_caption(text, turn["translation"])
    return turn


def playback_breakdown(lines, source_seconds):
    """Account for the whole delay at 1x, independently of clip boundaries."""
    if not lines or source_seconds <= 0:
        raise ValueError("Expected a nonempty replay")
    first = finish = lines[0]["received"]
    stalled = longest = queued = speech = 0.0
    for row in lines:
        arrival = row["received"]
        duration = row["duration"]
        delay = arrival - finish
        stalled += max(0.0, delay)
        longest = max(longest, delay)
        queued = max(queued, -delay)
        speech += duration
        finish = max(finish, arrival) + duration
    return {
        "first": first,
        "voice": speech,
        "extra": speech - source_seconds,
        "idle": stalled,
        "longest_idle": longest,
        "peak_queue": queued,
        "finish": finish,
        "tail": finish - source_seconds,
    }


PACKET = FRAME * 2
LIMIT = 375


@dataclass
class Span:
    """Single writer (microphone) and single reader (delivery) on one event loop."""

    onset: int
    gap: int = 0
    pcm: bytearray = field(default_factory=bytearray)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    closed: bool = False
    sent: int = 0
    sequence: int = 0
    previous: dict | None = None
    checked: int = 0
    playback_end: float = 0
    attempted: dict = field(default_factory=dict)

    def append(self, data, final):
        if self.closed or len(data) != PACKET:
            raise ValueError("Broken microphone stream")
        self.pcm.extend(data)
        self.closed = final
        self.changed.set()

    def queued(self, seconds):
        # A presentation estimate only. Don't change the pitch or speaking rate.
        self.playback_end = max(self.playback_end, time.monotonic()) + seconds

    def skip_playback(self):
        self.playback_end = 0
        self.changed.set()

    async def next_window(self):
        while True:
            self.changed.clear()
            size = min(LIMIT, len(self.pcm) // PACKET)
            if self.closed and not size:
                return None
            if self.closed and len(self.pcm) <= LIMIT * PACKET:
                return bytes(self.pcm), [], True
            if size >= 27 and (size >= LIMIT or size >= self.checked + 4):
                buf = bytes(self.pcm[: size * PACKET])
                cuts = candidates(buf)
                # A first pass may end before the next word is legible.
                # Retry once with another second of context, without
                # polling an unchanged candidate on every packet.
                fresh = [cut for cut in cuts if size >= self.attempted.get(cut[0], 0)]
                if size == LIMIT:
                    # Legacy recognition ceiling. Prefer a real dip with
                    # enough trailing speech to recognize the next section.
                    late = [at for at, ms in cuts if 250 <= at <= 350 and ms >= 100]
                    return buf[: max(late, default=LIMIT) * PACKET], [], True
                # If Malayalam playback already covers the next words, use a
                # longer source reference. Release short clauses before we
                # run out of queued audio. Never wait on a genuine endpoint.
                hold = self.playback_end - time.monotonic() - 1.8
                if fresh and hold > 0:
                    longer = [cut for cut in fresh if cut[0] >= 54]
                    if not longer:
                        # Recheck the held clause when playback drains, even
                        # when no new mic packet arrives. The event is also
                        # signalled on skip, new speech and a real endpoint.
                        try:
                            await asyncio.wait_for(self.changed.wait(), hold)
                        except TimeoutError:
                            pass
                        continue
                    fresh = longer
                if fresh:
                    self.checked = size
                    for x, ms in fresh[:2]:
                        self.attempted[x] = (
                            size + 13
                            if ms >= 100 and x not in self.attempted
                            else LIMIT + 1
                        )
                    return buf, fresh[:2], False
            await self.changed.wait()

    def commit(self, n, turn):
        if not 0 < n <= min(LIMIT, len(self.pcm) // PACKET):
            raise ValueError("Invalid commit")
        first = self.onset + self.sent
        self.sent += n
        self.sequence += 1
        self.previous = turn
        self.attempted.clear()
        self.checked = 0
        del self.pcm[: n * PACKET]
        return first, first + n - 1
