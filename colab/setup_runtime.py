"""Set up an isolated, notebook-only Swara runtime. No inbound connections."""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path.cwd()
DATA = ROOT / ".asr-panel"
VOICE = DATA / "tts"
MT = DATA / "mt"
DH = VOICE / "dh"
REPOS = {
    "gama": ("Thanushttk/gama", "377e3c1bc6e2aade8866f216b7647e328c111a35"),
    "shruti": ("udgamlabs/Shruti-ONNX", "a15d53d46583a36213432797e4f5318d9f552437"),
    "bodhan": (
        "Bonenk/indic-translate-GGUF",
        "5ff8e645285b3bb4343c6abd2987f7f73f70490e",
    ),
    "vocos": ("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, path, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (not sha or digest(path) == sha):
        return
    tmp = path.with_suffix(".part")
    print("Downloading", path.name, flush=True)
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(2**20):
                        out.write(chunk)
            if sha and digest(tmp) != sha:
                raise ValueError("Checksum mismatch")
            tmp.replace(path)
            return
        except (requests.RequestException, ValueError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(
                    f"Could not download {path.name} ({type(exc).__name__}). Retry setup."
                ) from None
            time.sleep(2 + attempt)


def hf(repo, name, path, sha=None):
    from huggingface_hub import hf_hub_download

    model, revision = REPOS[repo]
    if path.is_file() and (not sha or digest(path) == sha):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {repo}/{name}", flush=True)
    # The Hub client can resume multi-GB transfers and uses Xet where available.
    # Download anonymously and keep one copy in the VM.
    cached = Path(hf_hub_download(model, name, revision=revision, token=False))
    if sha and digest(cached) != sha:
        raise ValueError(f"Checksum mismatch for {name}")
    path.unlink(missing_ok=True)
    path.symlink_to(cached)


def setup(*, review=False):
    import torch

    print(
        "Compute",
        torch.cuda.get_device_name() if torch.cuda.is_available() else "Colab CPU",
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "shruti-onnx==0.2.0",
            "huggingface_hub",
            "hf-xet",
            *(
                []
                if review
                else [
                    "vocos==0.1.0",
                    "praat-parselmouth",
                    "soundfile",
                    "tensorboard",
                    "safetensors",
                    "einops",
                ]
            ),
            "pyyaml",
        ],
        check=True,
    )
    name = "llama-b13689-bin-ubuntu-cuda-12.8-x64.tar.gz"
    archive = MT / name
    fetch(
        "https://github.com/ggml-org/llama.cpp/releases/download/b13689/" + name,
        archive,
        "ffa0bc3461b9b395b26bacfe1eae9510725985e4f11042863e1df27ca1d423c0",
    )
    binary = MT / "llama13/llama-server"
    if not binary.exists():
        with tarfile.open(archive) as tf:
            tf.extractall(MT / "linux", filter="data")
        binary.parent.mkdir(exist_ok=True)
        binary.symlink_to(next((MT / "linux").rglob("llama-server")))
    dirs = [binary.resolve().parent]
    for site in sys.path:
        dirs.extend(Path(site).glob("nvidia/*/lib"))
    os.environ["LD_LIBRARY_PATH"] = ":".join(
        [*map(str, dirs), os.getenv("LD_LIBRARY_PATH", "")]
    )
    check = subprocess.run(
        [str(binary), "--version"], capture_output=True, text=True, check=False
    )
    # The server can start successfully with its dynamically loaded CUDA
    # backend missing. Test device discovery before accepting CPU fallback.
    devices = subprocess.run(
        [str(binary), "--list-devices"], check=False, capture_output=True, text=True
    )
    if (
        (torch.cuda.is_available() and "CUDA0" not in devices.stdout)
        or check.returncode
        or "libcublas.so.12" in check.stderr
        or "libcudart.so.12" in check.stderr
    ):
        extra = MT / "cuda12"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--target",
                str(extra),
                "nvidia-cuda-runtime-cu12",
                "nvidia-cublas-cu12",
            ],
            check=True,
        )
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            [*map(str, extra.glob("nvidia/*/lib")), os.environ["LD_LIBRARY_PATH"]]
        )
    subprocess.run([str(binary), "--list-devices"], check=True)
    hf(
        "gama",
        "indic-streaming-stt.nemo",
        ROOT / "gama/model.nemo",
        "1f0949f560f3e14b80b77fa0f483aa480ef23abecc198508b73e337fdad84eb0",
    )
    gguf = "indic-translate-Q4_K_M.gguf"
    hf(
        "bodhan",
        gguf,
        MT / "bodhan" / gguf,
        "bbd7eafaac275b8a12071d24a58c50485c1f46570378baf8609cdc03bbc315f0",
    )
    if not review:
        hf("vocos", "config.yaml", VOICE / "vocos/config.yaml")
        hf(
            "vocos",
            "pytorch_model.bin",
            VOICE / "vocos/pytorch_model.bin",
            "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
        )
    # The verified private pack supplies the adapted Malayalam model.
    for code in ("ta", "hi", "ml") if review else ("ta", "hi"):
        for f in ("decoder.onnx", "encoder.onnx", "frontend.onnx", "shruti.json"):
            hf("shruti", f"{code}/onnx-int8/{f}", ROOT / "shruti" / code / f)
    print("Public models ready.")


def voice_pack(manifest):
    # The pack is separate from the shareable notebook. Never load unverified Python.
    options = [Path("/content/Swara-voice.zip"), ROOT / "Swara-voice.zip"]
    pack = next((p for p in options if p.is_file()), None)
    if not pack:
        raise FileNotFoundError(
            "Upload Swara-voice.zip using the Files sidebar, wait for completion and run this cell again."
        )
    if not zipfile.is_zipfile(pack):
        raise ValueError("Wait for Swara-voice.zip to finish uploading, then retry.")
    with zipfile.ZipFile(pack) as z:
        for name, checksum in manifest.items():
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            with z.open(name) as inp, tmp.open("wb") as out:
                shutil.copyfileobj(inp, out, 2**20)
            if digest(tmp) != checksum:
                tmp.unlink()
                raise ValueError("The local voice pack does not match this notebook.")
            tmp.replace(dest)
    print("Private DhVaani pack and Malayalam encoder verified.")
