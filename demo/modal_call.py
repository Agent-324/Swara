"""One ephemeral Modal GPU shared by both Swara callers. No public inference URL."""

import asyncio
import io
import json
import socket
import struct
import sys
import time
import wave
import zipfile
from argparse import Namespace
from pathlib import Path

import host
import interpret
import numpy as np
import voice_codec
from aiohttp import WSMsgType
from bridge import Participant
from foreground import Gate, load_detector, page
from quick_replies import phrase, suggest

ROOT = host.ROOT
sys.path.insert(0, str(ROOT / "colab"))
from build import SOURCES
from private_pack import PACK, build


class Caller(Participant):
    offered = None
    simul = False
    pending = None

    async def reply(self, code):
        if not self.peer or not self.offered or code not in self.offered:
            return
        choice = self.offered[code]
        self.offered = None
        line = {
            "type": "quick",
            "text": phrase(choice, self.lang),
            "translation": phrase(choice, self.peer.lang),
            "target": self.peer.lang,
        }
        await self.peer.ws.send_json(line)
        await self.ws.send_json(dict(line, mine=True))

    async def listen(self):
        gate = Gate(self.backend.detector, whole_turn=True)
        previous_end = None
        credit, stamp = 25, time.monotonic()
        async for msg in self.ws:
            if (
                msg.type == WSMsgType.TEXT
                and msg.data.startswith("reply:")
                and len(msg.data) < 48
            ):
                await self.reply(msg.data)
                continue
            if self.simul and msg.type == WSMsgType.TEXT and msg.data == "skipVoice":
                if self.peer.pending:
                    self.peer.pending.skip_playback()
                continue
            if msg.type != WSMsgType.BINARY or len(msg.data) != 2560:
                break
            if not self.peer:
                continue
            now = time.monotonic()
            credit = min(40, credit + (now - stamp) * 13) - 1
            stamp = now
            if credit < 0:
                break
            self.number += 1
            self.frames.append((self.number, msg.data))
            await self.peer.ws.send_bytes(b"\0" + msg.data)
            pcm = np.frombuffer(msg.data, "<i2").astype("float32") / 32768
            gate.continuous = self.simul
            for last, _, final in gate.feed(self.number, pcm):
                if self.simul:
                    if last == gate.onset:
                        gap = (
                            0
                            if previous_end is None
                            else max(0, last - previous_end - 1)
                        )
                        if self.turns.full():
                            await self.ws.send_json(
                                {
                                    "type": "notice",
                                    "text": "Translation busy. Pause and repeat.",
                                }
                            )
                            self.pending = None
                        else:
                            self.pending = interpret.Span(last, gap)
                            self.turns.put_nowait(self.pending)
                    if self.pending is not None:
                        if (
                            len(self.pending.pcm)
                            >= 2 * interpret.LIMIT * interpret.PACKET
                        ):
                            await self.ws.close(
                                code=4010, message=b"Translation overloaded. Rejoin."
                            )
                            return
                        self.pending.append(self.phrase(last, last), final)
                    if final:
                        previous_end = gate.strong
                        self.pending = None
                    continue
                if not final:
                    continue
                if self.lang == self.peer.lang or self.turns.full():
                    text = (
                        "Choose different languages and rejoin."
                        if self.lang == self.peer.lang
                        else "Translation busy. Pause and repeat."
                    )
                    await self.ws.send_json({"type": "notice", "text": text})
                    continue
                first = gate.onset
                gap = 0 if previous_end is None else first - previous_end - 1
                previous_end = gate.strong
                self.turns.put_nowait(
                    (first, last, self.phrase(first, last), max(0, gap))
                )

    async def caption(self, first, last, gap, event, **meta):
        line = {
            "type": "line",
            "onset": first,
            "last": last,
            "pauseMs": min(320, gap * 80),
            "target": self.peer.lang,
            "text": event["text"],
            "translation": event["translation"],
        }
        line.update(meta)
        choices = suggest(event["text"]) or suggest(event["translation"])
        self.peer.offered = {f"reply:{last}:{choice}": choice for choice in choices}
        replies = {
            key: phrase(c, self.peer.lang) for key, c in self.peer.offered.items()
        }
        await self.peer.ws.send_json(dict(line, replies=replies))
        await self.ws.send_json(dict(line, mine=True))

    async def voice_packet(self, last, event):
        if event.startswith(b"fLaC") and not getattr(self.peer, "flac", False):
            event = voice_codec.decode_voice(event)
        await self.peer.ws.send_bytes(struct.pack("<BI", 1, last) + event)

    async def notice(self, text):
        for caller in (self, self.peer):
            await caller.ws.send_json({"type": "notice", "text": text})

    async def whole(self, lock, first, last, pcm, gap, **meta):
        turn = None
        try:
            async with lock, asyncio.timeout(50):
                async for event in self.backend.stream(pcm, self.lang, self.peer.lang):
                    if isinstance(event, dict):
                        turn = event
                        await self.caption(first, last, gap, event, **meta)
                    elif turn and event.startswith((b"RIFF", b"fLaC")):
                        await self.voice_packet(last, event)
        except Exception as exc:  # noqa: BLE001 - remote model failures are per turn
            print("Turn failed:", type(exc).__name__)
            await self.notice(
                "Voice unavailable. See captions."
                if turn
                else "Translation failed. Try original audio."
            )
        return turn

    async def interpret_span(self, lock, span):
        worker = self.backend.worker
        while (window := await span.next_window()) is not None:
            buf, cuts, final = window
            gap = span.gap if not span.sent else 0
            meta = {"turn": span.onset, "section": span.sequence + 1}
            try:
                async with lock, asyncio.timeout(50):
                    self.backend.touch()
                    n, turn = await worker.review.remote.aio(
                        voice_codec.compress(buf, 16000),
                        self.lang,
                        self.peer.lang,
                        cuts,
                        final,
                        span.previous,
                    )
                    if n and (
                        n > len(buf) // interpret.PACKET
                        or (not final and n not in dict(cuts))
                    ):
                        raise ValueError("Unverified interval")
                    if final and n != len(buf) // interpret.PACKET:
                        raise ValueError("Incomplete final")
            except Exception as exc:  # noqa: BLE001 - fall back on remote failure
                print("Review failed:", type(exc).__name__)
                if final:
                    first = span.onset + span.sent
                    count = len(buf) // interpret.PACKET
                    turn = await self.whole(
                        lock, first, first + count - 1, buf, gap, **meta
                    )
                    span.commit(count, turn)
                continue
            if not n:
                await self.peer.ws.send_json(
                    {"type": "draft", "text": "Draft · " + turn["draft"]}
                )
                continue
            first, last = span.commit(n, turn)
            await self.caption(first, last, gap, turn, **meta)
            try:
                async with lock, asyncio.timeout(50):
                    sound = await worker.say.remote.aio(
                        voice_codec.compress(buf[: n * interpret.PACKET], 16000), turn
                    )
                await self.voice_packet(last, sound)
                if (
                    self.peer.lang == "ml"
                    and voice_codec.soundfile is not None
                    and len(sound) > 44
                ):
                    with voice_codec.soundfile.SoundFile(io.BytesIO(sound)) as clip:
                        span.queued(len(clip) / clip.samplerate)
            except Exception as exc:  # noqa: BLE001 - preserve committed captions
                print("Voice failed:", type(exc).__name__)
                await self.notice(
                    "Voice unavailable. See captions or replay the original."
                )

    async def deliver(self, lock):
        while True:
            item = await self.turns.get()
            if isinstance(item, interpret.Span):
                await self.interpret_span(lock, item)
            else:
                await self.whole(lock, *item)

    async def run(self, session, lock, pair):
        await self.ws.send_json({"type": "ready"})
        await pair(self)
        tasks = [
            asyncio.create_task(self.listen()),
            asyncio.create_task(self.deliver(lock)),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


class Backend:
    worker = None

    @staticmethod
    def touch():
        """The phone service overrides this to extend the idle deadline."""

    def __init__(self, stream):
        self.stream = stream
        self.detector = load_detector()
        if self.detector is None:
            raise RuntimeError("Silero detector missing")

    def caller(self, ws, lang):
        user = Caller(ws, lang, True)
        user.backend = self
        return user

    @staticmethod
    def page():
        html = (
            page()
            .replace('id="pilot" hidden', 'id="pilot"')
            .replace("Google Colab", "Modal")
            .replace("notebook: true", 'cloud: "Modal"')
        )
        if "Modal via Cloudflare" not in html or 'cloud: "Modal"' not in html:
            raise RuntimeError("Missing cloud consent")
        return html


def public_image(modal):
    # Only allowlisted model code and public downloads go into image layers.
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libgomp1", "libsndfile1", "ca-certificates")
        .pip_install(
            "torch==2.8.0", "torchaudio==2.8.0", "requests", "scipy", "numpy<2.3"
        )
        .workdir("/swara")
        .add_local_file(
            ROOT / "colab/setup_runtime.py", "/swara/colab/setup_runtime.py", copy=True
        )
        .run_commands(
            "mkdir -p tts translation && touch tts/__init__.py translation/__init__.py colab/__init__.py && python -c 'from colab.setup_runtime import setup; setup()'"
        )
    )


def make_worker(modal, app, *, shared=True, mobile=False):
    image = public_image(modal).add_local_file(
        PACK, "/content/Swara-voice.zip", copy=False
    )
    for name in [*SOURCES, "colab/pack_manifest.json"]:
        if name != "colab/setup_runtime.py":
            image = image.add_local_file(ROOT / name, "/swara/" + name)
    image = image.add_local_file(ROOT / "demo/spoken_time.py", "/swara/spoken_time.py")
    image = image.add_local_file(ROOT / "demo/turn_audio.py", "/swara/turn_audio.py")
    image = image.add_local_file(ROOT / "demo/voice_codec.py", "/swara/voice_codec.py")
    image = image.add_local_file(ROOT / "demo/interpret.py", "/swara/interpret.py")
    image = image.add_local_file(
        ROOT / "demo/shared_weights.py", "/swara/shared_weights.py"
    )

    @app.cls(
        image=image,
        gpu=["L40S", "L4", "A10", "T4"],
        cpu=2,
        memory=12288,
        max_containers=1,
        scaledown_window=45 if mobile else 120,
        timeout=60,
        startup_timeout=360,
        retries=0,
        serialized=True,
        include_source=False,
    )
    class Engine:
        @modal.enter()
        def start(self):
            import os
            import subprocess
            import sys

            import torch

            os.chdir("/swara")
            sys.path.insert(0, "/swara")
            from colab import setup_runtime as setup

            if not torch.cuda.is_available():
                raise RuntimeError("GPU required")
            libs = [(setup.MT / "llama13/llama-server").resolve().parent]
            for site in [*sys.path, str(setup.MT / "cuda12")]:
                libs.extend(Path(site).glob("nvidia/*/lib"))
            os.environ["LD_LIBRARY_PATH"] = ":".join(
                [*map(str, libs), os.getenv("LD_LIBRARY_PATH", "")]
            )
            setup.voice_pack(json.loads(Path("colab/pack_manifest.json").read_text()))
            from shared_weights import SharedWeights

            from colab.session import Swara

            self.engine = Swara(weight_bank=SharedWeights if shared else None)
            # Capture only once the final tensor addresses are fixed. The
            # memory comparison mode rebinds weights, so leave it eager.
            if shared:
                self.engine.asr.prepare_graph()
            if "CUDA0" not in subprocess.check_output(
                [str(setup.MT / "llama13/llama-server"), "--list-devices"], text=True
            ):
                raise RuntimeError("Bodhan CUDA backend missing")
            print("Ready on", torch.cuda.get_device_name())

        @modal.method()
        def turn(
            self, pcm, source, target, expressive=True, share=False, compressed=False
        ):
            import numpy as np
            import torch
            from turn_audio import memory_caption, memory_terms, render_turn
            from voice_codec import decompress, encode_voice

            from colab.session import LANGS
            from tts.live import synthesize

            if compressed:
                pcm = decompress(pcm, 16000, 30)
            if (
                source not in LANGS
                or target not in LANGS
                or source == target
                or not 6400 <= len(pcm) <= 960000
            ):
                raise ValueError("Invalid audio or language")
            if share and self.engine.bank is None:
                from shared_weights import SharedWeights

                self.engine.bank = SharedWeights(self.engine)
            torch.cuda.reset_peak_memory_stats()
            samples = np.frombuffer(pcm, "<i2").astype("float32") / 32768
            text = self.engine.transcribe(samples, source)
            if source == "en":
                text = memory_terms(text)
            turn = self.engine.translate(text, target)
            if target == "ml":
                turn["translation"] = memory_caption(text, turn["translation"])
            yield turn
            if self.engine.bank:
                self.engine.bank.activate("voice")
            audio = render_turn(
                self.engine.voice, turn, samples, synthesize, expressive
            )
            free, total = torch.cuda.mem_get_info()
            print(
                "VRAM MiB · torch peak allocated, peak reserved, device used at end:",
                *(
                    n // 2**20
                    for n in (
                        torch.cuda.max_memory_allocated(),
                        torch.cuda.max_memory_reserved(),
                        total - free,
                    )
                ),
            )
            yield encode_voice(audio) if compressed else audio

        @modal.method()
        def review(self, data, source, target, cuts, final, previous):
            import numpy as np
            from interpret import FRAME, PAIR, choose, translate
            from voice_codec import decompress

            if {source, target} != PAIR:
                raise ValueError("Unsupported interpreting direction")
            samples = (
                np.frombuffer(decompress(data, 16000, 30), "<i2").astype("float32")
                / 32768
            )
            if len(samples) % FRAME or len(samples) < 3 * FRAME:
                raise ValueError("Expected complete frames")
            if final:
                n, text = len(samples) // FRAME, self.engine.transcribe(samples, source)
            else:
                n, text = choose(self.engine, samples, source, cuts)
            if not n:
                return 0, {"draft": text}
            return n, translate(self.engine, text, source, target, previous)

        @modal.method()
        def say(self, data, turn, exclude_ml_cue=False):
            # Optional duration experiment for paired replays only. Callers
            # and warmup keep the original duration until listening passes.
            import numpy as np
            from turn_audio import render_turn
            from voice_codec import decompress, encode_voice

            from tts.live import synthesize

            samples = (
                np.frombuffer(decompress(data, 16000, 30), "<i2").astype("float32")
                / 32768
            )
            if self.engine.bank:
                self.engine.bank.activate("voice")
            return encode_voice(
                render_turn(
                    self.engine.voice,
                    turn,
                    samples,
                    synthesize,
                    True,
                    exclude_ml_cue=exclude_ml_cue,
                )
            )

        @modal.exit()
        def close(self):
            if hasattr(self, "engine"):
                self.engine.close()

    return Engine


def sample(filename="Swara-colab-synthetic-test.wav"):
    with wave.open(str(host.CACHE / filename)) as clip:
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
            raise ValueError("Expected mono synthetic test")
        data = np.frombuffer(clip.readframes(clip.getnframes()), "<i2").astype(
            "float32"
        )
        return (
            np.interp(
                np.arange(0, len(data), clip.getframerate() / 16000),
                np.arange(len(data)),
                data,
            )
            .astype("<i2")
            .tobytes()
        )


def verify(events, target="ml"):
    line, sound = events
    start, end = {
        "ml": (0xD00, 0xD7F),
        "ta": (0xB80, 0xBFF),
        "hi": (0x900, 0x97F),
        "en": (97, 122),
    }[target]
    if not line["text"].strip() or not any(
        start <= ord(c) <= end for c in line["translation"].lower()
    ):
        raise ValueError(f"No {target} caption")
    with wave.open(io.BytesIO(sound)) as w:
        signal = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        if (
            w.getframerate() != 24000
            or w.getnchannels() != 1
            or w.getsampwidth() != 2
            or w.getnframes() < 2400
            or signal.std() < 10
        ):
            raise ValueError("No audible voice")
    print("Synthetic test:", line["text"], "→", line["translation"])
    return (
        np.interp(np.arange(0, len(signal), 1.5), np.arange(len(signal)), signal)
        .astype("<i2")
        .tobytes()
    )


def verify_pack():
    import hashlib

    if not PACK.is_file():
        build()
    manifest = json.loads((ROOT / "colab/pack_manifest.json").read_text())
    with zipfile.ZipFile(PACK) as archive:
        if sorted(archive.namelist()) != sorted(manifest):
            raise ValueError("Unexpected files in voice pack")
        for name, expected in manifest.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Voice pack failed verification")


def main(desktop=None):
    host.require_call_workspace()
    import modal

    host.dependencies(False)
    compare = "--compare-memory" in sys.argv
    checking = "--check-only" in sys.argv or compare
    expressive = "--standard-voice" not in sys.argv
    for port in () if checking else (8778, 8779):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    clip = sample()
    backend = Backend(None)
    backend.page()
    verify_pack()
    if desktop is None and (
        input(
            "Confirm $0 Modal spend limit, available free credits and private pack upload. Type START: "
        ).strip()
        != "START"
    ):
        return
    app = modal.App("swara-call")
    if desktop:
        desktop.starting(app)
        if desktop.stop.is_set():
            return
    with modal.enable_output():
        Worker = make_worker(
            modal, app, shared=not compare and "--resident" not in sys.argv
        )
        with app.run():
            if desktop:
                desktop.warming()
                if desktop.stop.is_set():
                    return
            worker = Worker()

            def check(label, pcm, source, target, mode, share=False):
                start = time.monotonic()
                events = []
                for event in worker.turn.remote_gen(pcm, source, target, mode, share):
                    events.append(event)
                    print(
                        label,
                        "caption" if isinstance(event, dict) else "voice",
                        round(time.monotonic() - start, 2),
                        "s",
                    )
                return verify(events, target), events

            check("Cold", clip, "en", "ml", expressive)
            if desktop and desktop.stop.is_set():
                return
            reply, _ = check("Warm", clip, "en", "ml", expressive)
            if compare:
                cases = [
                    (clip, "en", "ml"),
                    (clip, "en", "ta"),
                    (clip, "en", "hi"),
                    (reply, "ml", "en"),
                ]
                baseline = [
                    check("Resident " + dst, pcm, src, dst, True)[1]
                    for pcm, src, dst in cases
                ]
                for (pcm, src, dst), expected in zip(cases, baseline, strict=True):
                    _, actual = check("Shared " + dst, pcm, src, dst, True, True)
                    if actual != expected:
                        raise RuntimeError(f"Caption or waveform changed for {dst}")
                    print("Identical transcript, translation and WAV:", dst)
                return
            if checking:
                for pcm, source, target in [
                    (clip, "en", "ta"),
                    (clip, "en", "hi"),
                    (reply, "ml", "en"),
                    (clip, "en", "ml"),
                ]:
                    for mode in (False, True):
                        check(
                            f"{source}-{target} expressive={mode}",
                            pcm,
                            source,
                            target,
                            mode,
                        )
                return

            def stream(pcm, source, target):
                compressed = voice_codec.soundfile is not None
                if compressed:
                    pcm = voice_codec.compress(pcm, 16000)
                return worker.turn.remote_gen.aio(
                    pcm, source, target, expressive, False, compressed
                )

            backend.stream = stream
            backend.worker = worker
            backend.desktop = desktop
            args = Namespace(
                local=False,
                backup=False,
                no_browser=bool(desktop) or "--no-browser" in sys.argv,
            )
            if desktop:
                desktop.connecting()
                if desktop.stop.is_set():
                    return
            # Modal selects a selector loop on Windows. Cloudflared requires
            # a proactor loop for its subprocess pipes. Scope it to the room.
            factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
            with asyncio.Runner(loop_factory=factory) as runner:
                runner.run(host.main(args, cloud_worker=backend))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
