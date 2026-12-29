"""Build a local-only model input for the owner's temporary Colab runtime."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / ".asr-panel/Swara-voice.zip"


def build():
    # Keep a working archive if the installed models changed or packaging failed.
    files = json.loads((ROOT / "colab/pack_manifest.json").read_text(encoding="utf8"))
    temp = PACK.with_suffix(".zip.partial")
    try:
        with ZipFile(temp, "w", ZIP_STORED) as archive:
            for name, expected in files.items():
                source = (ROOT / name).resolve()
                if not source.is_relative_to(ROOT) or not source.is_file():
                    raise FileNotFoundError(f"Missing Swara model component: {name}")
                with source.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Unexpected model component: {name}")
                archive.write(source, name)
        temp.replace(PACK)
    finally:
        temp.unlink(missing_ok=True)
    print(PACK, PACK.stat().st_size)


if __name__ == "__main__":
    build()
