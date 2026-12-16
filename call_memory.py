"""Per-connection word corrections. No audio, transcript or vectors written to disk."""
from collections import OrderedDict
from difflib import SequenceMatcher
import unicodedata

import numpy as np


def key(word):
    return "".join(c for c in unicodedata.normalize("NFC", word.casefold())
                   if unicodedata.category(c)[0] in "LMN")


def aligned_words(text, raw, vectors):
    """Keep only unchanged words with a corresponding acoustic representation."""
    words = text.split()
    source = [key(w) for w in raw]
    target = [key(w) for w in words]
    if len(source) != len(vectors) or len(target) > 120:
        return {}
    matches = SequenceMatcher(None, source, target, autojunk=False).get_matching_blocks()
    return {j + k: (target[j+k], vectors[i+k]) for i, j, n in matches for k in range(n)
            if len(target[j+k]) >= 3 and not any(c.isdigit() for c in target[j+k])}


class CallMemory:
    def __init__(self):
        self.recent = OrderedDict()
        self.learned = OrderedDict()
        self.examples = OrderedDict()

    def forget(self):
        self.examples.clear()
        self.learned.clear()

    def observe(self, phrase, raw, vectors, verified):
        """Collect only short, anchored disagreements with a verified English line."""
        source = [key(w) for w in raw]
        target = [key(w) for w in verified.split()]
        if len(source) != len(vectors) or max(len(source), len(target)) > 80:
            return
        for tag, a, b, i, j in SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
            if tag != "replace" or b - a != 1 or j - i != 1:
                continue
            word, fix = source[a], target[i]
            if (len(word) < 3 or len(fix) < 3 or not fix.isascii() or not fix.isalpha()
                    or any(c.isdigit() for c in word)):
                continue
            left = source[a-1] if a and i and source[a-1] == target[i-1] else ""
            right = source[b] if b < len(source) and j < len(target) and source[b] == target[j] else ""
            if max(len(left), len(right)) < 2:
                continue
            identity = (left, word, right)
            prior = self.examples.get(identity)
            vector = vectors[a]
            count = 1
            if prior and prior[0] == fix and float(prior[1] @ vector) >= 0.86:
                count = prior[2] + (prior[3] != phrase)
            self.examples[identity] = (fix, vector.copy(), count, phrase)
            self.examples.move_to_end(identity)
            if len(self.examples) > 32:
                self.examples.popitem(last=False)

    def draft_matches(self, words):
        """Find completed words only. The last word may still be changing."""
        if not self.examples or len(words) > 80:
            return []
        tokens = [key(w) for w in words]
        matches = []
        for index, token in enumerate(tokens[:-1]):
            if token in self.learned:
                continue
            for (left, word, right), (fix, example, count, _) in self.examples.items():
                if token != word or count < 2:
                    continue
                if left and (not index or left != tokens[index-1]):
                    continue
                if right and right != tokens[index+1]:
                    partial = tokens[index+1]
                    if not (left and index + 2 == len(tokens) and len(partial) >= 2
                            and right.startswith(partial)):
                        continue
                matches.append((index, fix, example))
        return matches

    @staticmethod
    def revise_draft(words, vectors, matches):
        output = words.copy()
        changed = []
        for index, fix, example in matches:
            if index < len(vectors) and float(vectors[index] @ example) >= 0.86:
                old = words[index]
                output[index] = fix + old[len(old.rstrip(".,?!।")):]
                changed.append(index)
        return " ".join(output), changed

    def correct(self, phrase, index, replacement):
        if type(phrase) is not int or type(index) is not int or not isinstance(replacement, str):
            return False
        entry = self.recent.get(phrase, {}).get(index)
        if not entry or not key(replacement) or len(replacement) > 48 or any(
                c.isspace() or c.isdigit() or unicodedata.category(c) == "Cc" for c in replacement):
            return False
        original, vector = entry
        self.learned[original] = (vector, replacement)
        self.learned.move_to_end(original)
        if len(self.learned) > 32:
            self.learned.popitem(last=False)
        return True

    def apply(self, phrase, text, raw, vectors):
        words = text.split()
        entries = aligned_words(text, raw, vectors)
        self.recent[phrase] = entries
        if len(self.recent) > 6:
            self.recent.popitem(last=False)
        changed = []
        for i, (original, vector) in entries.items():
            if original not in self.learned:
                continue
            example, replacement = self.learned[original]
            if float(vector @ example) >= 0.86:
                punctuation = words[i][len(words[i].rstrip(".,?!।")):]
                words[i] = replacement.rstrip(".,?!।") + punctuation
                changed.append(i)
        return " ".join(words) if changed else text, list(entries), changed
