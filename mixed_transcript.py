"""Reconcile repeated interim captions with a shorter cross-language final."""
from collections import deque
from pathlib import Path
import re
import unicodedata


def script(word):
    for char in word:
        if char.isalpha():
            return unicodedata.name(char, "").split(" ")[0]
    return ""


def key(word):
    return word.casefold().strip(".,!?।:;…\"'“”")


def common_words():
    # Use the local tokenizer only as a guard against rewriting common words.
    path = Path(__file__).parent / "model" / "vocabulary.txt"
    try:
        with path.open(encoding="utf8") as vocab:
            return {t[1:].strip().casefold() for t in vocab if t.startswith("Ġ")
                    and t[1:].strip().isascii() and t[1:].strip().isalpha()}
    except OSError:
        return set()


COMMON = common_words()
NATIVE = {"ta": "TAMIL", "ml": "MALAYALAM", "hi": "DEVANAGARI"}


def consonants(word):
    # This comparison never generates text. Both spellings must come from ASR.
    chars = []
    for c in word:
        if c.isascii():
            chars.append(c.lower())
        else:
            name = unicodedata.name(c, "").split()
            if "LETTER" in name:
                chars.append(name[-1].lower())
            elif name and name[-1] == "ANUSVARA":
                chars.append("m")
    sounds = "".join(chars).replace("ch", "s").replace("sh", "s")
    if word.isascii():
        sounds = re.sub("c(?=[aou])", "k", sounds)
        sounds = re.sub("ge$", "j", sounds).removesuffix("w")
    else:
        sounds = sounds.replace("nya", "na")
    sounds = sounds.translate(str.maketrans("bdgcv", "ptksw"))
    skeleton = re.sub("[aeiouh]", "", sounds).replace("mk", "nk")
    return re.sub(r"(.)\1+", r"\1", skeleton)


def parallel_spellings(keys, row, allowed):
    """Accept a fully transliterated draft only if the entire span aligns."""
    if len(keys) != len(row) or len(keys) < 3:
        return {}
    pairs = {}
    english = 0
    for i, (k, w) in enumerate(zip(keys, row)):
        if k == w:
            english += int(k in COMMON)
            continue
        if script(k) == "LATIN" and script(w) in allowed and k.isalpha():
            latin, native = k, w
        elif script(w) == "LATIN" and script(k) in allowed and w.isalpha():
            latin, native = w, k
        else:
            return {}
        sound = consonants(latin)
        if not sound or sound != consonants(native):
            return {}
        if latin in COMMON and len(sound) >= 2:
            english += 1
            if w == latin:
                pairs[i] = w
        elif w == native and len(latin) >= 3:
            pairs[i] = w
    return pairs if english and len(pairs) >= 2 else {}


def align_scripts(text, drafts, language):
    """Restore a spelling only at the same position beside an unchanged anchor."""
    if not COMMON or language == "en":
        return text
    tokens = text.split()
    if not 2 <= len(tokens) <= 80:
        return text
    keys = list(map(key, tokens))
    allowed = {NATIVE[language]} if language in NATIVE else set(NATIVE.values())
    evidence = [dict() for _ in tokens]
    complete = set()
    for draft in drafts:
        row = list(map(key, draft.split()))
        if len(row) > len(keys):
            continue
        scripts = {script(t) for t in row} - {""}
        if not scripts <= allowed | {"LATIN"} or len(scripts & allowed) > 1:
            continue
        pairs = parallel_spellings(keys, row, allowed)
        if pairs and any(len(consonants(w)) >= 2 and
                         sum(i < len(d) and key(d[i]) == w for d in
                             (line.split() for line in drafts)) >= 2
                         for i, w in pairs.items()):
            for i, w in pairs.items():
                evidence[i].setdefault(w, 0)
            complete.update(pairs.items())
        if len(scripts) != 2:
            continue
        anchors = {script(w) for w, k in zip(row, keys) if w == k and len(w) >= 2}
        for i, word in enumerate(row):
            source, dest = script(keys[i]), script(word)
            if source == dest or not word or not keys[i]:
                continue
            if source == "LATIN" and dest in allowed and "LATIN" in anchors:
                if keys[i] in COMMON or not keys[i].isalpha() or len(keys[i]) < 4:
                    continue
            elif source in allowed and dest == "LATIN" and source in anchors:
                if word not in COMMON:
                    continue
            else:
                continue
            sound = consonants(word)
            if len(sound) >= 2 and sound == consonants(keys[i]):
                evidence[i][word] = evidence[i].get(word, 0) + 1
    for i, options in enumerate(evidence):
        if len(options) != 1:
            continue
        replacement, votes = next(iter(options.items()))
        if votes >= 2 or (i, replacement) in complete:
            start = tokens[i].casefold().find(keys[i])
            tokens[i] = tokens[i][:start] + replacement + tokens[i][start+len(keys[i]):]
    return " ".join(tokens) if tokens != text.split() else text


class MixedTranscript:
    def __init__(self, language="india"):
        self.drafts = deque(maxlen=64)
        self.language = language
        self.previous = ""

    def observe(self, text):
        self.drafts.append(text[:4096])

    def finish(self, text):
        drafts = list(self.drafts)
        self.drafts.clear()
        previous, self.previous = self.previous, text
        text = align_scripts(text, drafts, self.language)
        words = text.split()
        if len(words) < 2 or len(drafts) < 3 or self.language == "en":
            return text
        # A revision can discard a complete sentence at a language switch.
        # Require repeated evidence for BOTH the sentence and the transition.
        # Never append an unfinished tail or replace an overlapping final.
        first = key(words[0])
        target = script(first)
        if not target or len(first) < 2:
            return text
        for draft in reversed(drafts):
            parts = re.split(r"(?<=[.!?।])\s+", draft, maxsplit=1)
            prefix = parts[0]
            tokens = prefix.split()
            if len(tokens) < 3 or not re.search(r"[.!?।]$", prefix):
                continue
            source = script(tokens[0])
            if not source or target == source:
                continue
            if any(script(t) not in (source, "") for t in tokens):
                continue
            head = [key(t) for t in tokens[:3]]
            if " ".join(head) in " ".join(key(t) for t in (previous.split() + words)):
                continue
            if sum(d.startswith(prefix) for d in drafts) < 2:
                continue
            switches = 0
            for d in drafts:
                row = d.split()
                if [key(t) for t in row[:3]] != head:
                    continue
                transition = next((t for t in row if script(t) == target), "")
                if key(transition) == first:
                    switches += 1
            if switches >= 2:
                return prefix + " " + text
        return text
