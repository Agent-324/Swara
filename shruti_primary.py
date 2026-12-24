"""Choose the source of a final caption. This decision never runs another model."""

import re
from collections import Counter

from automatic_review import letters
from code_mix import NATIVE, written_languages


def decision(
    gama, candidate, pair, *, hint=None, verified=False, corrections=False, strong=False
):
    """Give a ready specialist precedence, including when it disagrees on the first word."""
    if verified:
        return "english"
    if corrections:
        return "corrections"
    if pair not in NATIVE:
        return "no-pair"
    if not candidate or not candidate.strip():
        return "unavailable"
    if not strong and hint and hint[0] in NATIVE and hint[0] != pair:
        return "conflict"
    native = set(written_languages(gama)) & NATIVE.keys()
    if native - {pair} and not (
        strong and len(native) == 1 and not re.search("[ऀ-ॿ]", gama)
    ):
        return "conflict"
    scripts = set(written_languages(candidate))
    if not scripts or scripts - {pair, "en"}:
        return "conflict"
    if re.findall(r"\d+", gama) != re.findall(r"\d+", candidate):
        return "numbers"
    # Avoid substituting a clipped fragment or a runaway decoder loop.
    left, right = len(letters(gama)), len(letters(candidate))
    if right > 768 or (left and (right * 3 < left or right > 3 * left + 8)):
        return "length"
    tokens = candidate.casefold().split()
    if any(len(set(tokens[i : i + 5])) == 1 for i in range(len(tokens) - 4)):
        return "repetition"
    return "shruti"


def protects_drafts(gama, candidate, drafts, pair):
    """Avoid dropping English switches corroborated by both recent Malayalam drafts."""
    if pair != "ml" or len(drafts) < 2:
        return True

    def english(text):
        return Counter(re.findall("[a-z]{2,}", text.casefold()))

    recent = list(drafts)[-2:]
    supported = english(gama) & english(recent[0]) & english(recent[1])
    return not (supported - english(candidate))
