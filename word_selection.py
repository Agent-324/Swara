"""Recover individual English words supported by both local decoders."""

import re
from collections import Counter
from difflib import SequenceMatcher

from automatic_review import letters, sound_key
from code_mix import LATIN, NATIVE, written_languages
from mixed_transcript import COMMON

# A suffix such as a local case ending belongs to the original speaker.
EDGE = re.compile(r"^([^\w]*)(.*?)([.,!?।:;…]*)$")
ENGLISH_ROOT = re.compile(r"([a-zA-Z]+)(-?[஀-௿ഀ-ൿ]*)$")
NATIVE_WORD = re.compile("[ऀ-ॿ஀-௿ഀ-ൿ]")


def sound(word):
    # Tamil and Malayalam spellings of the same loan word can differ in voicing.
    word = re.sub(r"c(?=[^eiyh])", "k", word.lower().replace(" ", ""))
    return sound_key(word)


def plausible(original, replacement, anchored):
    """Compare one Indic spelling with a word or two-word name from Shruti."""
    left, right = sound(original), sound(replacement)
    if len(right) < 2 or len(left) < 2:
        return False
    if left == right:
        return len(right) >= 3 or (anchored and replacement.lower() in COMMON)
    # Permit a single consonant difference only in longer known words.
    if not anchored or replacement.lower() not in COMMON or min(len(left), len(right)) < 3:
        return False
    return (
        left[0] == right[0]
        and left[-1] == right[-1]
        and SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.8
    )


def english_choice(original, candidate, supported):
    """Require evidence beyond a similar sound to override a Latin token."""
    match = ENGLISH_ROOT.fullmatch(original)
    if not match or candidate not in COMMON or not original[0].islower():
        return None
    word, suffix = match.groups()
    if word == candidate or min(len(word), len(candidate)) < 3:
        return None
    a, b = sound(word), sound(candidate)
    if min(len(a), len(b)) < 2:
        return None
    if word in COMMON:
        # Retain valid forms unless there is separate phonetic and contextual evidence.
        if a != b or not (supported or (suffix and len(a) >= 4 and word[:2] == candidate[:2])):
            return None
    elif (
        not supported
        and SequenceMatcher(None, word, candidate).ratio() < 0.72
        or a != b
        and (a[0] != b[0] or SequenceMatcher(None, a, b).ratio() < 0.75)
    ):
        return None
    return candidate + suffix


def recover_english(text, alternate, code, drafts=()):
    """Use the existing Shruti result. Keep ambiguous alignments, digits and the opening intact."""
    if (
        not text
        or not alternate
        or code not in NATIVE
        or text == alternate
        or max(len(text), len(alternate)) > 768
        or not LATIN.search(alternate)
    ):
        return text
    if (
        re.findall(r"\d+", text) != re.findall(r"\d+", alternate)
        or set(written_languages(text)) & NATIVE.keys() != {code}
        or set(written_languages(alternate)) - {code, "en"}
    ):
        return text
    source, target = text.split(), alternate.split()
    if max(len(source), len(target)) > 80 or min(len(source), len(target)) < 2:
        return text
    keys = list(map(letters, source))
    other = list(map(letters, target))
    previous = Counter(w.lower() for w in LATIN.findall(text))
    earlier = Counter(w.lower() for s in drafts for w in set(LATIN.findall(s)))
    ops = SequenceMatcher(None, keys, other, autojunk=False).get_opcodes()
    anchor = any(tag == "equal" and keys[i] for tag, i, *_ in ops)
    changes = {}
    supported_positions = set()
    for tag, i, j, k, end in ops:
        if tag != "replace" or j - i > 12 or end - k > 12:
            continue
        pos = k
        for index in range(i, j):
            token = source[index]
            if re.search(r"\d", token):
                continue
            edges = EDGE.fullmatch(token)
            if not edges:
                continue
            prefix, body, suffix = edges.groups()
            if LATIN.search(token):
                at = k + index - i
                if not (
                    index
                    and anchor
                    and j - i == end - k
                    and at >= pos
                    and previous[LATIN.search(body)[0].lower()] == 1
                    and LATIN.fullmatch(other[at])
                    and not previous[other[at]]
                ):
                    continue
                replacement = english_choice(body, other[at], earlier[other[at]] >= 2)
                if replacement:
                    changes[index] = prefix + replacement + suffix
                    pos = at + 1
                continue
            if not NATIVE_WORD.search(body):
                continue
            root, dash, ending = body.partition("-")
            options = []
            for at in range(pos, end):
                if abs((at - k) - (index - i)) > 2 or not LATIN.fullmatch(other[at]):
                    continue
                for size in (1, 2):
                    if at + size > end or (size == 2 and not LATIN.fullmatch(other[at + 1])):
                        continue
                    candidate = " ".join(other[at : at + size])
                    if plausible(root, candidate, anchor) or (
                        anchor
                        and size == 1
                        and earlier[candidate] >= 2
                        and not previous[candidate]
                        and len(candidate) >= 3
                        and abs(at - k - index + i) <= 1
                    ):
                        options.append((at, size))
            if len(options) != 1:
                continue
            at, size = options[0]
            supported_positions.add(index)
            pos = at + size
            if index == 0:
                continue
            word = " ".join(LATIN.search(w).group() for w in target[at:pos])
            changes[index] = prefix + word + dash + ending + suffix
    # A list of names may have no common written anchor. One coincidence is insufficient.
    if not changes or (
        not anchor and (len(changes) < 2 or len(supported_positions) < 0.75 * len(source))
    ):
        return text
    return " ".join(changes.get(i, w) for i, w in enumerate(source))


# Common call vocabulary with unambiguous full-token spellings. Render from
# the first Gama draft, so a matching Shruti opening need not revise it later.
CALL_WORDS = {
    "hello": "ஹலோ ஹலொ ஹலோவ் ஹெல்லோ ഹലോ ഹലൊ ഹെലോ ഹലോ हॅलो हेलो हैलो",
    "okay": "ஓகே ஓகேய் ஓக்கே ഓക്കെ ഓക്കേ ഓകെ ഓകേ ओके",
    "sir": "சார் ஸார் സാർ സർ സാറ്",
    "madam": "மேடம் മാഡം മേഡം",
    "sorry": "ஸாரி സോറി",
    "please": "ப்ளீஸ் பிளீஸ் പ്ലീസ്",
    "thanks": "தேங்க்ஸ் தாங்க்ஸ் താങ്ക്സ് താങ്ക്‌സ്",
    "welcome": "வெல்கம் വെൽക്കം",
    "number": "நம்பர் നമ്പർ",
    "mobile": "மொபைல் മൊബൈൽ",
    "contact": "காண்டாக்ட் കോൺടാക്ട്",
    "order": "ஆர்டர் ഓർഡർ",
    "booking": "புக்கிங் ബുക്കിംഗ് ബുക്കിങ്",
    "delivery": "டெலிவரி ഡെലിവറി",
    "address": "அட்ரஸ் അഡ്രസ്",
    "timing": "டைமிங் ടൈമിംഗ് ടൈമിങ്",
    "payment": "பேமெண்ட் പേയ്മെന്റ് പെയ്മെന്റ്",
    "amount": "அமௌன்ட் എമൗണ്ട്",
    "account": "அக்கவுண்ட் അക്കൗണ്ട്",
    "ticket": "டிக்கெட் ടിക്കറ്റ്",
    "bus": "பஸ் ബസ് ബസ്സ്",
    "office": "ஆபீஸ் ഓഫീസ്",
}
CALL_FORMS = {form: word for word, variants in CALL_WORDS.items() for form in variants.split()}
CALL_TOKEN = re.compile(r"[^\s.,?!:;।…]+")


def call_spellings(text):
    """Keep attached suffixes, longer words, names and already-Latin text intact."""
    return CALL_TOKEN.sub(lambda m: CALL_FORMS.get(m[0], m[0]), text)
