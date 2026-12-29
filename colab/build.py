"""Generate the notebook from reviewed sources without embedding any user data."""

import json

from private_pack import ROOT

SOURCES = [
    "gama_stream.py",
    "shruti_review.py",
    "translation/live.py",
    "translation/local.py",
    "tts/engines.py",
    "tts/fast_decoder.py",
    "tts/sampler.py",
    "tts/live.py",
    "tts/service.py",
    "tts/delivery.py",
    "colab/setup_runtime.py",
    "colab/session.py",
]


def build():
    cells = []

    def add(kind, name, text):
        cell = {
            "id": name,
            "cell_type": kind,
            "metadata": {"id": name},
            "source": text.strip().splitlines(True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        "start",
        """
# Swara · Voice translation
English · Malayalam · Tamil · Hindi

Run cells **1–3** once per session. Choose a **free T4** from *Runtime → Change runtime type*. If Colab offers only a purchase, stop and reconnect later. This notebook runs locally inside the Colab VM. No external inference API, account key or public tunnel is used.

1. Start setup. About 8 GB of public model downloads are required.
2. While setup runs, open **Files** on the left. Upload your local **Swara-voice.zip** into **/content** (not sample_data). Wait for the upload to finish before cell 2. This is the private DhVaani and Malayalam encoder pack. Keep it private.
3. Load the models. Use cell 4 for an optional short recording with the speaker’s permission. Colab deletes runtime files when the VM is recycled. Clear saved outputs before sharing.

This notebook translates one speaker’s clip at a time. Use the local app for two-person calls.
""",
    )
    files = {name: (ROOT / name).read_text(encoding="utf8") for name in SOURCES}
    for package in ("tts", "translation", "colab"):
        files[package + "/__init__.py"] = ""
    setup = """#@title 1 · Install dependencies and load public model files
from pathlib import Path
import sys, os, json, gc, torch
if not torch.cuda.is_available():
    raise RuntimeError("Switch to a free T4 runtime. Do not purchase units.")
root = Path('/content/Swara')
root.mkdir(exist_ok=True)
os.chdir(root)
sys.path.insert(0,str(root)) if str(root) not in sys.path else None
# Only source files from this project. No weights, audio or access credentials.
sources = {
"""
    setup += "".join(f"    {name!r}: {content!r},\n" for name, content in files.items())
    setup += """}
for name, content in sources.items():
    path = root / name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content,encoding='utf8')
import importlib
from colab import setup_runtime
importlib.reload(setup_runtime)
voice_pack = setup_runtime.voice_pack
setup_runtime.setup()
"""
    add("code", "setup", setup)
    manifest = json.loads(
        (ROOT / "colab/pack_manifest.json").read_text(encoding="utf8")
    )
    add(
        "code",
        "pack",
        "#@title 2 · Verify and extract the private voice pack\nvoice_pack("
        + repr(manifest)
        + ")",
    )
    add(
        "code",
        "load",
        """#@title 3 · Load the four speech and translation models
if "swara" in globals():
    swara.close()
    del swara
    gc.collect()
    torch.cuda.empty_cache()
from colab.session import Swara
swara = Swara()
""",
    )
    add(
        "markdown",
        "usage",
        """### Translate a clip
Use a clear recording of **3–8 seconds**. Choose your source language and a different target. For code-mixed speech choose the Indian language. Only use a voice with permission. The transcription, translation and generated voice appear below the cell. The original voice is used as a reference for this clip only.""",
    )
    add(
        "code",
        "clip",
        """#@title 4 · Translate one recording
source = "English" #@param ["English", "Malayalam", "Tamil", "Hindi"]
target = "Malayalam" #@param ["English", "Malayalam", "Tamil", "Hindi"]
speaker_permission = False #@param {type:"boolean"}
def translate_clip():
    from google.colab import files
    from IPython.display import Audio, display
    languages = dict(English="en",Malayalam="ml",Tamil="ta",Hindi="hi")
    if not speaker_permission:
        print("Enable speaker_permission only with the speaker's agreement.")
        return
    if source == target:
        print("Select two different languages.")
        return
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        uploads = files.upload(target_dir=folder)
        if len(uploads) != 1:
            print("Select one clip.")
            return
        result, sound = swara.process(next(iter(uploads.values())), languages[source], languages[target])
        print(source, result['text'])
        print(target, result['translation'])
        display(Audio(data=sound, autoplay=False))
translate_clip()
""",
    )
    add(
        "markdown",
        "info",
        """### Model credits and cleanup
[Swara](https://github.com/Agent-324/Swara) uses [Gama](https://huggingface.co/Thanushttk/gama), [Shruti](https://huggingface.co/udgamlabs/Shruti-ONNX), [Bodhan Q4_K_M](https://huggingface.co/Bonenk/indic-translate-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13689), [DhVaani 0.5](https://huggingface.co/ARTPARK-IISc/DhVaani-0.5) and [Vocos](https://huggingface.co/charactr/vocos-mel-24khz). DhVaani is CC BY-NC 4.0. Use the supplied weights only under their applicable licenses.

Choose **Runtime → Disconnect and delete runtime** when finished to release the GPU and clear temporary files. The notebook remains in Drive.""",
    )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "private_outputs": True},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
        },
        "cells": cells,
    }
    for cell in cells:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    path = ROOT / "colab/Swara.ipynb"
    path.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    print(path, path.stat().st_size)


if __name__ == "__main__":
    build()
