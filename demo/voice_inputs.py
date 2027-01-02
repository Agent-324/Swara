"""Validate opt-in human references for the offline English to Malayalam panel."""

import json
import re

import numpy as np
import soundfile as sf

ID = re.compile(r"clip-[a-zA-Z0-9_-]{1,48}")


def recordings(folder):
    """Read only directly named WAVs. Keep personal identifiers out of reports."""
    manifest = folder / "clips.json"
    if manifest.is_symlink() or folder.is_symlink():
        raise ValueError("Use a local directory and regular manifest")
    records = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not 1 <= len(records) <= 100:
        raise ValueError("Provide 1–100 clips")
    seen = set()
    checked = []
    reviewed = {}
    for row in records:
        if not isinstance(row, dict) or row.get("consent") is not True:
            raise ValueError("Each speaker must agree to the local cloning trial")
        name = row.get("id")
        if (
            not isinstance(name, str)
            or not ID.fullmatch(name)
            or name.casefold() in seen
        ):
            raise ValueError("Expected unique clip- identifiers")
        seen.add(name.casefold())
        text, target = row.get("english"), row.get("malayalam")
        if any(
            not isinstance(s, str) or not 1 <= len(s.strip()) <= 350
            for s in (text, target)
        ):
            raise ValueError("Expected short, nonempty English and Malayalam text")
        if not re.search("[a-zA-Z]", text) or not re.search("[അ-ൿ]", target):
            raise ValueError("Check the language of each field")
        if "spoken" in row:
            variant = row["spoken"]
            if (
                not isinstance(variant, str)
                or not re.search("[അ-ൿ]", variant)
                or len(variant.strip()) >= len(target.strip())
                or re.findall(r"\d+", variant) != re.findall(r"\d+", target)
            ):
                raise ValueError("Check shorter Malayalam script and numbers")
            reviewed[name] = variant.strip()
        path = folder / (name + ".wav")
        if (
            path.is_symlink()
            or not path.is_file()
            or path.resolve().parent != folder.resolve()
        ):
            raise ValueError("Provide each WAV directly inside the input folder")
        info = sf.info(path)
        if (
            info.format != "WAV"
            or info.channels != 1
            or not 16000 <= info.samplerate <= 48000
            or not 3.5 <= info.duration <= 8
        ):
            raise ValueError(f"{name} requires 3.5–8 seconds of mono WAV at 16–48 kHz")
        x, rate = sf.read(path, dtype="float32")
        if not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-4:
            raise ValueError(f"Invalid or silent audio in {name}")
        if rate != 16000:
            from scipy.signal import resample_poly

            x = resample_poly(x, 16000, rate)
            x /= max(1, float(np.max(np.abs(x))))
        checked.append((name, x, text.strip(), target.strip(), "ml"))
    if reviewed and len(reviewed) != len(checked):
        raise ValueError("Provide spoken versions for every clip or omit them all")
    return checked, reviewed
