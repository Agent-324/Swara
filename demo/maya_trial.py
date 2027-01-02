"""Single-seat, synthetic-only voice comparison. No public endpoint or deployment."""

import io
import json
import sys
import time
import wave
from pathlib import Path

ENGINE = "c6b376868e268551d065c4206193e96257bef4a1"
WEIGHTS = "87a83efdd6551e038246b6b37836a6264713eec3"


def compare(rows, backend, revision):
    # Executed in isolated images. Maya provides its own unrelated tts package.
    import os

    import numpy as np
    import torch

    clock = time.perf_counter
    torch.set_num_threads(2)
    if backend == "maya":
        from maya3 import Maya3TTS
        from maya3.hub import resolve

        repo = "maya-research/maya2-native"
        paths = resolve(repo, revision=revision)
        model = Maya3TTS.from_pretrained(
            paths["ckpt"],
            backbone_dir=paths["backbone_dir"],
            mimi_dir=paths["mimi_dir"],
            ecapa_dir=paths["ecapa_dir"],
            max_seats=1,
            voices=False,
        )

        def render(row, x, arm):
            info = {}
            start = clock()
            chunks = []
            first = None
            for pcm in model.stream(
                row["translation"],
                lang=row["target"],
                ref_audio=(x, 16000),
                ref_text=row["text"],
                ref_lang=row["source"],
                mode="icl_spk",
                seed=42,
                info=info,
                max_frames=180,
                timeout=25,
            ):
                if first is None:
                    first = clock() - start
                chunks.append(pcm)
            if not chunks:
                raise ValueError("No output")
            return (
                np.concatenate(chunks).astype("<i2").tobytes(),
                first,
                clock() - start,
                str(info.get("reason")),
            )

        arms = ["maya"]
    else:
        os.chdir("/swara")
        sys.path.insert(0, "/swara")
        from colab.setup_runtime import voice_pack

        voice_pack(json.loads(Path("colab/pack_manifest.json").read_text()))
        from functools import partial

        from turn_audio import render_turn

        from tts.engines import Cloner
        from tts.fast_decoder import TextCondition
        from tts.live import synthesize
        from tts.sampler import VoiceSampler

        model = Cloner("dh", "cuda")
        model.net.forward_text_inference_gt_duration = TextCondition(model.net, False)
        model.net.solver.sample = VoiceSampler(model.net.solver, "cuda")

        def render(row, x, arm):
            start = clock()
            sound = render_turn(
                model, row, x, partial(synthesize, adaptive_ml=arm == "tuned"), True
            )
            elapsed = clock() - start
            with wave.open(io.BytesIO(sound), "rb") as wav:
                return wav.readframes(wav.getnframes()), elapsed, elapsed, "whole"

        arms = ["baseline", "tuned"]
    result = []
    for i, (row, raw) in enumerate([rows[0], *rows], -1):
        x = np.frombuffer(raw, "<i2").astype("f") / 32768
        for arm in arms if i % 2 == 0 else arms[::-1]:
            if i < 0 and arm == "tuned":
                continue
            pcm, first, elapsed, stop = render(row, x, arm)
            if i >= 0:
                result.append(
                    (
                        {
                            "id": row["id"],
                            "arm": arm,
                            "first": first,
                            "elapsed": elapsed,
                            "seconds": len(pcm) / 48000,
                            "stop": stop,
                            "source": len(x) / 16000,
                            "gpu": torch.cuda.get_device_name(),
                            "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
                        },
                        pcm,
                    )
                )
            print(arm, i, round(first, 3), round(elapsed, 3), stop, flush=True)
    return result


def main():
    if "--zero-spend-verified" not in sys.argv:
        raise SystemExit("Check $0 cap and unused Starter balance first")
    import modal
    import modal_call
    from desktop_worker import budget
    from voice_trial import OUT, prepare

    modal_call.host.require_call_workspace()
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if (
        workspace.name
        != (modal_call.host.CACHE / "swara-workspace.txt")
        .read_text(encoding="utf-8-sig")
        .strip()
    ):
        raise RuntimeError("Unexpected workspace")
    folder = OUT / "cloud"
    rows = []
    for row in prepare("synthetic", cloud=True):
        with wave.open(str(folder / "ref" / (row["id"] + ".wav")), "rb") as file:
            rows.append((row, file.readframes(file.getnframes())))
    if len(rows) != 16:
        raise RuntimeError("Expected 16 paired synthetic utterances")
    for backend in ("maya", "dh"):
        path = folder / (backend + "-cloud.json")
        if path.exists():
            print("Skipping completed", backend)
            continue
        remaining = budget(workspace.billing.summary())
        if remaining < 4:
            raise RuntimeError("Insufficient free credit buffer")
        print("Estimated credits", remaining, flush=True)
        app = modal.App("swara-voice-comparison")
        if backend == "maya":
            image = (
                modal.Image.debian_slim(python_version="3.12")
                .apt_install("git", "libsndfile1", "libgomp1", "ca-certificates")
                .pip_install("torch==2.8.0", "torchaudio==2.8.0")
                .pip_install(
                    "git+https://github.com/MayaResearch/maya2-native.git@" + ENGINE
                )
                .env({"HF_HUB_DISABLE_TELEMETRY": "1"})
                .run_commands(
                    f"python -c \"from maya3.hub import resolve;resolve('maya-research/maya2-native',revision='{WEIGHTS}')\""
                )
            )
        else:
            modal_call.verify_pack()
            root = Path(__file__).resolve().parents[1]
            image = modal_call.public_image(modal).add_local_file(
                modal_call.PACK, "/content/Swara-voice.zip"
            )
            for name in [n for n in modal_call.SOURCES if n.startswith("tts/")] + [
                "colab/pack_manifest.json"
            ]:
                image = image.add_local_file(root / name, "/swara/" + name)
            for name in ["turn_audio.py", "spoken_time.py"]:
                image = image.add_local_file(root / "demo" / name, "/swara/" + name)
        worker = app.function(
            image=image,
            gpu="L40S",
            cpu=2,
            memory=16384,
            timeout=300,
            retries=0,
            scaledown_window=2,
            max_containers=1,
            serialized=True,
            include_source=False,
        )(compare)
        with modal.enable_output(), app.run():
            result = worker.remote(rows, backend, WEIGHTS)
        for record, pcm in result:
            dest = folder / record["arm"]
            dest.mkdir(exist_ok=True)
            with wave.open(str(dest / (record["id"] + ".wav")), "wb") as w:
                w.setparams((1, 2, 24000, 0, "NONE", ""))
                w.writeframes(pcm)
        path.write_text(json.dumps([r for r, _ in result]), encoding="utf8")


if __name__ == "__main__":
    main()
