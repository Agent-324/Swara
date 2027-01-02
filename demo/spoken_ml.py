"""Offline, source-checked wording alternatives for English to Malayalam.

Each rule has English evidence and matches whole Malayalam words. Do not
use Python regex word boundaries for Malayalam dependent vowel signs.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Phrase:
    evidence: str
    phrase: str
    shorter: str


RULES = (
    Phrase(r"phone (?:application|app)", "ഫോൺ ആപ്ലിക്കേഷൻ", "ഫോൺ ആപ്പ്"),
    Phrase(r"phone (?:application|app)", "ഫോൺ ആപ്ലിക്കേഷനിൽ", "ഫോൺ ആപ്പിൽ"),
    Phrase(r"mobile (?:application|app)", "മൊബൈൽ ആപ്ലിക്കേഷൻ", "മൊബൈൽ ആപ്പ്"),
    Phrase(r"first", "ആദ്യത്തെ", "ആദ്യ"),
    Phrase(r"second", "രണ്ടാമത്തെ", "രണ്ടാം"),
    Phrase(r"third", "മൂന്നാമത്തെ", "മൂന്നാം"),
    Phrase(r"fourth", "നാലാമത്തെ", "നാലാം"),
    Phrase(r"(?:a lot of|lots of|plenty of|much)", "ധാരാളം", "ഏറെ"),
    Phrase(r"could hear", "കേൾക്കാൻ കഴിഞ്ഞു", "കേൾക്കാനായി"),
    Phrase(r"could see", "കാണാൻ കഴിഞ്ഞു", "കാണാനായി"),
    Phrase(r"(?:could|able to) finish", "പൂർത്തിയാക്കാൻ കഴിഞ്ഞു", "പൂർത്തിയാക്കാനായി"),
    Phrase(r"on the way home", "വീട്ടിലേക്ക് പോകുന്ന വഴിയിൽ", "വീട്ടിലേക്കുള്ള വഴിയിൽ"),
    Phrase(r"on the way back", "തിരിച്ചു പോകുന്ന വഴിയിൽ", "മടക്കവഴിയിൽ"),
    Phrase(r"on the way back", "തിരിച്ചുപോകുന്ന വഴിയിൽ", "മടക്കവഴിയിൽ"),
    Phrase(r"next week", "അടുത്ത ആഴ്ച", "അടുത്താഴ്ച"),
    Phrase(r"last week", "കഴിഞ്ഞ ആഴ്ച", "കഴിഞ്ഞാഴ്ച"),
    Phrase(r"asked", "ചോദിക്കുകയുണ്ടായി", "ചോദിച്ചു"),
    Phrase(r"met", "കണ്ടുമുട്ടുകയുണ്ടായി", "കണ്ടുമുട്ടി"),
    Phrase(r"before lunch", "ഉച്ചഭക്ഷണത്തിന് മുമ്പ്", "ഉച്ചയൂണിന് മുമ്പ്"),
    Phrase(r"after lunch", "ഉച്ചഭക്ഷണത്തിന് ശേഷം", "ഉച്ചയൂണിന് ശേഷം"),
    Phrase(r"at the same time", "ഒരേ സമയത്ത്", "ഒരേസമയം"),
)
# Only reduce attributive ordinals. Never change a standalone ordinal.
NOUNS = (
    r"(?= (?:കോൾ|ദിവസം|ഘട്ടം|മുറി|ബസ്|ട്രെയിൻ|ചോദ്യം|പരീക്ഷണം|തവണ|യാത്ര|ക്ലാസ്)(?:[.,!?]|\s|$))"
)
ORDINALS = {"ആദ്യത്തെ", "രണ്ടാമത്തെ", "മൂന്നാമത്തെ", "നാലാമത്തെ"}
BLOCK = re.compile(r'[“”"«»…?!\d]|\.\.\.|[A-Za-z]|(?:^|\s)(?:ഉം|അം|ഹ്മ്)(?=[,\s]|$)')
COMPILED = tuple(
    (
        re.compile(r"\b(?:" + r.evidence + r")\b", re.IGNORECASE),
        re.compile(
            r"(?<!\S)"
            + re.escape(r.phrase)
            + (NOUNS if r.phrase in ORDINALS else r"(?=[.,;:]|\s|$)")
        ),
        r.shorter,
    )
    for r in RULES
)


def alternative(turn):
    """Return the original on uncertainty. No translation calls or time scaling."""
    value = turn["translation"]
    src = turn["text"]
    if (
        turn.get("source") != "en"
        or turn["target"] != "ml"
        or BLOCK.search(value)
        or re.search(
            r'[“”"«»…?!\d]|\.\.\.|\b(?:uh|um|hmm|not|never|no|without)\b|n[’\x27]t\b',
            src,
            re.IGNORECASE,
        )
        or re.search("ഇല്ല|ല്ല[.,; ]|വേണ്ട|അരുത്|ക്കരുത്", value)
    ):
        return value
    candidate = value
    for evidence, pattern, shorter in COMPILED:
        if pattern.search(candidate) and evidence.search(src):
            candidate = pattern.sub(shorter, candidate)
    if not 0.8 * len(value) <= len(candidate) < len(value):
        return value
    return candidate
