"""Local code-switch smoke tests. Run with the Gama service and Node available.

Source: eQOURSE, Multilingual Indian Conversational Speech (CC BY 4.0).
https://huggingface.co/datasets/eQOURSE/multilingual-speech/tree/68de945ebf85bf150419a895a3ee9653d9372020/audio
https://creativecommons.org/licenses/by/4.0/
Supply the directory containing Malayalam.wav and Tamil.wav as the argument.
Excerpts are downmixed and resampled. Boundaries extend the source annotations
to catch clipped words. These are development probes, not held-out CER scores.
"""
import argparse
import re
from pathlib import Path

from benchmark import live_replay, read_clip


CASES = [
    ("Malayalam", 0, 5, ["ഓണത്തിന്", "സദ്യ", "order", "പത്ത്"]),
    ("Malayalam", 82, 86, ["GPay", "number", "പറയാമോ"]),
    ("Malayalam", 82, 92, ["GPay", "number", "തൊണ്ണൂറ്റി നാല്", "തൊണ്ണൂറ്റിയാറ്", "പന്ത്രണ്ട്"]),
    ("Tamil", 2, 11, ["Airtel", "fiber", "connection", "work from home", "meeting", "miss"]),
    ("Tamil", 12, 19, ["sorry about that", "account number", "registered mobile"]),
]


def check(directory):
    issues = 0
    for language, start, end, terms in CASES:
        audio = read_clip(directory / (language + ".wav"))
        result = live_replay(audio[start * 16000:end * 16000], "auto")
        text = result["text"]
        missing = [term for term in terms if term.casefold() not in text.casefold()]
        unexpected = re.findall("[ऀ-ॿ]+", text)
        native = "[ഀ-ൿ]" if language == "Malayalam" else "[஀-௿]"
        if missing or unexpected or not re.search(native, text):
            issues += 1
        print(language, start, "missing", missing, "unexpected script", unexpected,
              "final ms", [p["tail_ms"] for p in result["phrases"]], flush=True)
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    raise SystemExit(bool(check(parser.parse_args().directory)))
