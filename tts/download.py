"""Download just the pinned local speech benchmark dependencies from Hugging Face."""

import argparse

from cases import ROOT
from huggingface_hub import snapshot_download

MODELS = {
    "dh": (
        "ARTPARK-IISc/DhVaani-0.5",
        "582a342b3eb310f973a8e0af06798b453234b6ab",
        [
            "model.json",
            "model.safetensors",
            "tokens.txt",
            "_backend/**/*.py",
            "_backend/LICENSE",
        ],
    ),
    "f5": (
        "ai4bharat/IndicF5",
        "fb652a96e508091045890dae5bb99fe511facbcf",
        [
            "checkpoints/vocab.txt",
            "model.safetensors",
            "f5_tts/model/*.py",
            "f5_tts/model/backbones/*.py",
        ],
    ),
    "dhee": (
        "dheeyantra/dhee-indic-f5",
        "b169ad1af92d659f9b85ac393510f8960e4a0690",
        ["model.safetensors"],
    ),
    "vocos": (
        "charactr/vocos-mel-24khz",
        "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21",
        ["config.yaml", "pytorch_model.bin"],
    ),
    "spk": (
        "Wespeaker/wespeaker-voxceleb-resnet34-LM",
        "f0c48c298fd835726c27956a5d617bad7115627e",
        ["voxceleb_resnet34_LM.onnx"],
    ),
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Only DhVaani and Vocos")
    args = parser.parse_args()
    for folder, (model, revision, files) in MODELS.items():
        if args.live and folder not in ("dh", "vocos"):
            continue
        snapshot_download(
            model,
            revision=revision,
            local_dir=ROOT / folder,
            allow_patterns=[*files, "README.md", "LICENSE"],
        )
