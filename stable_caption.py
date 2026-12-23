"""Make conservative edits to Shruti finals with the existing streaming evidence."""

import re
from collections import Counter
from difflib import SequenceMatcher

from automatic_review import letters
from code_mix import LATIN, NATIVE
from word_selection import call_spellings, sound

# Preserve case endings and particles as local-script text after the Latin root.
ENDINGS = {
    "ുകളിലേക്ക്": "കളിലേക്ക്",
    "ുകളിലും": "കളിലും",
    "ുകളിലെ": "കളിലെ",
    "ുകളിൽ": "കളിൽ",
    "ുകളുടെ": "കളുടെ",
    "ുകളാണ്": "കളാണ്",
    "ുള്ളത്": " ഉള്ളത്",
    "ുണ്ട്": " ഉണ്ട്",
    "ിലുള്ള": "ലുള്ള",
    "ായിട്ടുള്ള": " ആയിട്ടുള്ള",
    "ായതുകൊണ്ട്": " ആയതുകൊണ്ട്",
    "ിനാണ്": "-ഇനാണ്",
    "ൊന്നും": " ഒന്നും",
    "ിലേക്ക്": "ലേക്ക്",
    "ിലൂടെ": "ലൂടെ",
    "ിലും": "ലും",
    "ിലെ": "ലെ",
    "ിൽ": "-ഇൽ",
    "ിന്": "-ഇന്",
    "ിന്റെ": "-ഇന്റെ",
    "ിനു": "-ഇനു",
    "ിനെ": "നെ",
    "ുകൾ": "കൾ",
    "ുടെ": "-ഉടെ",
    "ും": "-ഉം",
    "ോ": "-ഓ",
    "ാണ്": " ആണ്",
    "ായി": " ആയി",
    "ൊന്ന്": " ഒന്ന്",
}
PUNCT = ".,?!।:;…"
MALAYALAM = re.compile(r"[ഀ-ൿ]+")
POLARITY = {
    "ഇല്ല",
    "അല്ല",
    "വേണ്ട",
    "ആണ്",
    "ഉണ്ട്",
    "അതെ",
    "ഇല്ലേ",
    "ஆம்",
    "ஆமா",
    "இல்ல",
    "இல்லை",
    "வேண்டாம்",
    "வேண்டும்",
}
LEAD_INS = {"ഇത്", "അത്", "இது", "அது", "வந்து"}


def spelling_key(token):
    # English -tion/-sion is usually written with a sibilant when borrowed.
    normalized = re.sub(r"[ts]ion", "shun", token.casefold()).replace("sch", "sk")
    # The doubled Malayalam nasal in borrowed -ing can appear twice in the key.
    key = sound(normalized)
    if normalized.endswith("ങ്ങ") and key.endswith("nknk"):
        return key[:-2]
    return key


def restore_root(word, key):
    """Return the suffix only when the native spelling supports this English root."""
    for ending, suffix in ENDINGS.items():
        if word.endswith(ending):
            root = word[: -len(ending)]
            if root and spelling_key(root) == key:
                return suffix
    if spelling_key(word) == key:
        return ""
    return None


def stable_opening(src, dst, code, history):
    if not src or not dst or len(history) < 2:
        return
    first = letters(src[0])
    if not re.fullmatch(NATIVE[code] + "+", first) or first == letters(dst[0]):
        return
    # Do not hold onto wrong-script starts, digits or an English name.
    other = letters(dst[0])
    if (
        not re.fullmatch(NATIVE[code] + "+", other)
        or {first, other} & POLARITY
        or re.search(r"\d", first + other)
    ):
        return
    if any(not draft or letters(draft[0]) != first for draft in history[-2:]):
        return
    if len(dst) > 1 and letters(dst[1]) == first:
        if (
            other in LEAD_INS
            and len(src) > 1
            and len(dst) > 2
            and letters(src[1]) == letters(dst[2])
        ):
            dst.pop(0)
        return
    # The two decoders may split the first phrase at different boundaries.
    shared_next = len(src) > 1 and len(dst) > 1 and letters(src[1]) == letters(dst[1])
    similarity = SequenceMatcher(None, first, other, autojunk=False).ratio()
    # A repeated function word in second position isn't sufficient evidence.
    same_sound = spelling_key(first) == spelling_key(other)
    if similarity >= 0.72 and same_sound and (len(first) <= len(other) + 1 or shared_next):
        dst[0] = src[0].rstrip(PUNCT) + dst[0][len(dst[0].rstrip(PUNCT)) :]


def restore_switches(src, dst, history):
    """Match stable English words to missing Malayalam spellings between shared anchors."""
    support = Counter(
        w for tokens in history for w in set(LATIN.findall(" ".join(tokens).casefold()))
    )
    present = Counter(w.casefold() for w in LATIN.findall(" ".join(dst)))
    available = Counter(w.casefold() for w in LATIN.findall(" ".join(src))) - present
    if not available:
        return
    ops = SequenceMatcher(None, list(map(letters, src)), list(map(letters, dst)), autojunk=False)
    for op, i, j, k, end in ops.get_opcodes():
        if op != "replace" or max(j - i, end - k) > 12:
            continue
        cursor = k
        for offset, token in enumerate(src[i:j]):
            # Gama may already attach a Malayalam case ending to a Latin root.
            match = re.fullmatch(r"([A-Za-z]+)(?:-?[ഀ-ൿ]+)?", token.strip(PUNCT))
            if not match:
                continue
            word = match[1]
            lower = word.casefold()
            if not available[lower] or support[lower] < 1 or len(word) < 3:
                continue
            key = spelling_key(word)
            if len(key) < 2:
                continue
            choices = []
            for pos in range(max(cursor, k + offset - 2), min(end, k + offset + 3)):
                raw = dst[pos].rstrip(PUNCT)
                other = raw.rstrip("\u200c\u200d")
                # A strongly repeated regular plural can survive a dropped English suffix.
                if (
                    len(other) >= 4
                    and other.isascii()
                    and other.isalpha()
                    and lower in (other.lower() + "s", other.lower() + "es")
                    and support[lower] >= 3
                    and end - k == j - i
                    and pos == k + offset
                ):
                    choices.append((pos, word + dst[pos][len(raw) :]))
                    continue
                if not MALAYALAM.fullmatch(other) or re.search(r"\d", other):
                    continue
                suffix = restore_root(other, key)
                if suffix is not None and (
                    support[lower] >= 2 or (len(key) >= 3 and suffix and pos == k + offset)
                ):
                    choices.append((pos, word + suffix + dst[pos][len(raw) :]))
            if len(choices) == 1:
                pos, replacement = choices[0]
                dst[pos] = replacement
                cursor = pos + 1
                available[lower] -= 1


def refine(gama, shruti, pair, drafts):
    if not gama or not shruti or pair not in NATIVE or len(drafts) < 2:
        return shruti
    if gama == shruti or max(len(gama), len(shruti)) > 768:
        return shruti
    src = call_spellings(gama).split()
    dst = shruti.split()
    if not src or not dst or max(len(src), len(dst)) > 80:
        return shruti
    history = [draft.split() for draft in drafts]
    stable_opening(src, dst, pair, history)
    if pair == "ml" and LATIN.search(gama):
        restore_switches(src, dst, history)
    return " ".join(dst)
