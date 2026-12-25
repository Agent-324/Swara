"""Public hosted model smoke tests. Only use the generated test clips."""

import argparse
import html
import json
import os
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from online_google import AUDIO_IDS, CASES, LANG, OUT, fixture

SPACES = {
    "translate27": "hysts-translategemma-27b-it",
    "translate4": "gnumanth-translategemma-4b-it",
    "sra15": "artpark-iisc-sravaani-multilingual-asr",
    "whisper": "hf-audio-whisper-large-v3",
    "indic": "ai4bharat-indic-seamless",
    "qwen": "qwen-qwen3-asr-demo",
    "iitm": "vikram-iitm-indic-asr-demo",
}

CASCADES = (
    "local-cpu",
    "local-cuda",
    "live-gemini-transcribe-live-1",
    "live-gemini-3.5-transcribe-live",
    "sra15",
)


def request(name, client, i, caption=None):
    row = CASES[i - 1]
    text, src, tgt = row["current"], row["source"], row["target"]
    if name == "memory":
        if caption is not None:
            text = caption
        url = "https://api.mymemory.translated.net/get?" + urlencode(
            {"q": text, "langpair": src + "|" + tgt}
        )
        with urlopen(url, timeout=14) as r:
            result = json.load(r)
        if int(result["responseStatus"]) != 200:
            raise RuntimeError(str(result["responseStatus"]))
        return html.unescape(result["responseData"]["translatedText"])
    if name == "translate27":

        def code(x):
            return "en" if x == "en" else x + "_IN"

        return client.submit(
            text, code(src), code(tgt), 96, api_name="/translate"
        ).result(timeout=50)
    if name == "translate4":

        def label(x):
            return x + " (" + LANG[x] + ")"

        return client.submit(
            text, label(src), label(tgt), api_name="/gradio_translate"
        ).result(timeout=50)
    from gradio_client import handle_file

    clip = handle_file(str(fixture(i)))
    endpoint, args = {
        "sra15": ("/transcribe", ["SraVaani 1.5", "Auto (any language)"]),
        "whisper": ("/transcribe", ["transcribe"]),
        "indic": ("/asr", [LANG[src]]),
        "qwen": ("/asr_inference", ["", "auto", False]),
        "iitm": ("/predict", []),
    }[name]
    return client.submit(clip, *args, api_name=endpoint).result(timeout=60)


def run(name, source=None):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ("-" + source if source else "") + ".jsonl")
    caps = {}
    if source:
        caps = {
            r["id"]: r["output"]
            for r in map(
                json.loads,
                (OUT / (source + ".jsonl")).read_text(encoding="utf8").splitlines(),
            )
            if r["output"] and r["id"] in AUDIO_IDS
        }
        if not caps:
            raise ValueError("No synthetic captions")
    try:
        if name != "memory":
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            from gradio_client import Client
        client = (
            None
            if name == "memory"
            else Client(
                "https://" + SPACES[name] + ".hf.space",
                verbose=False,
                download_files=False,
            )
        )
        ids = (
            AUDIO_IDS
            if name in SPACES and not name.startswith("translate")
            else [5, 2, 10, 4, 8, 12, 19, 22, 24, 13, 15, 17]
        )
        if name == "memory":
            ids = list(caps) if source else range(1, 25)
        done = (
            {r["id"] for r in map(json.loads, path.read_text().splitlines())}
            if path.exists()
            else set()
        )
        for i in ids:
            if i in done:
                continue
            t = time.perf_counter()
            out = request(name, client, i, caps.get(i))
            row = {
                "id": i,
                "output": out,
                "ms": round(1000 * (time.perf_counter() - t)),
            }
            print(name, i, str(out)[:95], flush=True)
            if not out:
                raise ValueError("Empty response")
            with path.open("a") as f:
                print(json.dumps(row), file=f)
            time.sleep(0.5)
        return True
    except Exception as e:  # noqa: BLE001 - hide error details that may contain keys
        print(name, type(e).__name__, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", nargs="+", choices=[*SPACES, "memory"])
    parser.add_argument(
        "--synthetic-asr",
        choices=CASCADES,
        help="Send the saved synthetic benchmark captions to MyMemory",
    )
    args = parser.parse_args()
    if args.synthetic_asr and args.provider != ["memory"]:
        parser.error("Only MyMemory supports caption replay")
    results = [run(name, args.synthetic_asr) for name in args.provider]
    if not all(results):
        raise SystemExit(1)
