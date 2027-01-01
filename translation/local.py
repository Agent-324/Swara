"""Local translation adapters. Weights are loaded explicitly, never downloaded here."""

import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / ".asr-panel/mt"
TAGS = {"ml": "mal_Mlym", "ta": "tam_Taml", "hi": "hin_Deva", "en": "eng_Latn"}
NAMES = {"ml": "Malayalam", "ta": "Tamil", "hi": "Hindi", "en": "English"}


def engine(folder, device):
    for directory in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ["PATH"]
    import ctranslate2

    return ctranslate2.Translator(
        str(ROOT / folder),
        device=device,
        compute_type="int8_float16" if device == "cuda" else "int8",
        intra_threads=4,
    )


class Nllb:
    def __init__(self, device="cuda", beam=3):
        import sentencepiece as sp

        self.model = engine("nllb", device)
        self.sp = sp.SentencePieceProcessor(
            model_file=str(ROOT / "nllb/sentencepiece.bpe.model")
        )
        self.beam = beam

    def translate(self, text, source, target):
        tokens = [TAGS[source], *self.sp.encode(text, out_type=str), "</s>"]
        out = self.model.translate_batch(
            [tokens],
            target_prefix=[[TAGS[target]]],
            beam_size=self.beam,
            max_decoding_length=96,
        )[0].hypotheses[0]
        return self.sp.decode(out[1:]).strip()


class Indic:
    def __init__(self, device="cuda", beam=3):
        import sentencepiece as sp
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
        from indicnlp.tokenize.indic_tokenize import trivial_tokenize
        from indicnlp.transliterate.unicode_transliterate import (
            UnicodeIndicTransliterator,
        )
        from sacremoses import MosesDetokenizer, MosesTokenizer

        self.normalizers = {
            c: IndicNormalizerFactory().get_normalizer(c) for c in ("hi", "ta", "ml")
        }
        self.tok = trivial_tokenize
        self.convert = UnicodeIndicTransliterator.transliterate
        self.en = MosesTokenizer(lang="en")
        self.detok = MosesDetokenizer(lang="en")
        self.models = {d: engine(d, device) for d in ("indic-en", "en-indic")}
        self.sp = {
            d: sp.SentencePieceProcessor(model_file=str(ROOT / d / "model.SRC"))
            for d in self.models
        }
        self.beam = beam

    def translate(self, text, source, target):
        if "en" not in (source, target):
            return self.translate(self.translate(text, source, "en"), "en", target)
        folder = "en-indic" if source == "en" else "indic-en"
        if source == "en":
            line = self.en.tokenize(text, escape=False, return_str=True)
        else:
            line = " ".join(self.tok(self.normalizers[source].normalize(text), source))
            line = self.convert(line, source, "hi")
        tokens = [
            TAGS[source],
            TAGS[target],
            *self.sp[folder].encode(line, out_type=str),
        ]
        out = (
            self.models[folder]
            .translate_batch([tokens], beam_size=self.beam, max_decoding_length=96)[0]
            .hypotheses[0]
        )
        line = "".join(out).replace("▁", " ").strip()
        if target == "en":
            return self.detok.detokenize(line.split())
        from indicnlp.tokenize.indic_detokenize import trivial_detokenize

        return trivial_detokenize(self.convert(line, "hi", target), target)


class Bodhan:
    def __init__(self, direct=False, timeout=45):
        self.timeout = timeout
        self.direct = direct

    def translate(self, text, source, target):
        if not self.direct and "en" not in (source, target):
            return self.translate(self.translate(text, source, "en"), "en", target)
        return self.complete(text, target)

    def complete(self, text, target, prefix=""):
        content = f"Translate the following text into {NAMES[target]}:\n\n{text}"
        body = {
            # Render the model card's single-turn prompt. llama.cpp adds BOS.
            "prompt": f"<|turn>user\n{content}<turn|>\n<|turn>model\n{prefix}",
            "stop": ["<turn|>"],
            "temperature": 0,
            # A translated paragraph may exceed the short-phrase budget,
            # especially when splitting Indian scripts into tokens.
            "n_predict": min(640, max(96, len(text) * 2)),
            "seed": 42,
        }
        req = Request(
            "http://127.0.0.1:8794/completion",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=self.timeout) as response:
            reply = json.load(response)
        if (
            reply.get("truncated")
            or reply.get("stop_type") == "limit"
            or reply.get("stopped_limit")
        ):
            raise ValueError("Incomplete translation")
        return reply["content"].strip()


def translate(model, text, source, target, previous=""):
    if source not in TAGS or target not in TAGS:
        raise ValueError("Unsupported language")
    if not text.strip() or source == target:
        return text
    if not previous:
        return model.translate(text, source, target)
    output = model.translate(previous + "\n\n" + text, source, target)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) == 2:
        return lines[-1]
    # Sentence models can flatten paragraphs. Preserve only the current turn.
    import re

    parts = re.split(r"(?<=[.!?।])\s+", output)
    if len(parts) == 2:
        return parts[-1]
    return model.translate(text, source, target)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Try one local translation of a short call turn"
    )
    parser.add_argument("source", choices=TAGS)
    parser.add_argument("target", choices=TAGS)
    parser.add_argument("text")
    parser.add_argument("--previous", default="")
    parser.add_argument(
        "--engine", choices=["indic", "nllb", "bodhan", "direct"], default="indic"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--beam", type=int, choices=[1, 3], default=1)
    args = parser.parse_args()
    model = (
        Bodhan(direct=args.engine == "direct")
        if args.engine in ("bodhan", "direct")
        else (Indic if args.engine == "indic" else Nllb)(args.device, args.beam)
    )
    print(translate(model, args.text, args.source, args.target, args.previous))
