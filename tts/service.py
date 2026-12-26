"""Loopback, single-flight DhVaani service. The HTTP process stays torch-free."""

import json
import os
import struct
import subprocess
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST = 8192 + 4 * 16000 * 10


def unpack(packet):
    meta, sep, audio = packet.partition(b"\n")
    if not sep or len(meta) > 8191 or not 3200 * 4 <= len(audio) <= 160000 * 4:
        raise ValueError("Bad reference length")
    data = json.loads(meta)
    if not isinstance(data, dict) or data.get("target") not in ("en", "hi", "ml", "ta"):
        raise ValueError("Invalid language")
    for field in ("text", "translation"):
        value = data.get(field)
        if not isinstance(value, str) or not 0 < len(value.strip()) <= 512:
            raise ValueError("Invalid prompt")
    samples = np.frombuffer(audio, dtype="<f4")
    if not np.isfinite(samples).all() or not 1e-6 < np.max(np.abs(samples)) <= 8:
        raise ValueError("Invalid PCM")
    return data, samples


class LocalVoice:
    def __init__(self, python, gpu):
        self.command = [
            str(python),
            "-X",
            "utf8",
            "-u",
            "-m",
            "tts.live",
            "cuda" if gpu else "cpu",
        ]
        self.lock = threading.Lock()
        self.process = None
        self.closed = False

    def close(self):
        self.closed = True
        self.stop()

    def stop(self):
        p, self.process = self.process, None
        if p is not None:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()

    def request(self, packet=None):
        if packet is not None:
            try:
                unpack(packet)
            except (ValueError, RecursionError):
                return 400, b""
        if not self.lock.acquire(timeout=0.15):
            return 429, b""
        timer = None
        try:
            if self.closed:
                return 503, b""
            if self.process is None or self.process.poll() is not None:
                self.stop()
                if packet is not None:
                    return 503, b""
                deps = ROOT / ".asr-panel/tts/deps"
                env = dict(os.environ, PYTHONPATH=str(deps), HF_HUB_OFFLINE="1")
                self.process = p = subprocess.Popen(
                    self.command,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                timer = threading.Timer(90, p.kill)
                timer.start()
                if self.closed or p.stdout.read(5) != b"READY":
                    raise OSError("Voice initialization failed")
            if packet is None:
                return 204, b""
            p = self.process
            timer = threading.Timer(12, p.kill)
            timer.start()
            p.stdin.write(struct.pack("<I", len(packet)) + packet)
            p.stdin.flush()
            (size,) = struct.unpack("<I", p.stdout.read(4))
            if size == 0:
                return 422, b""
            if size > 600000:
                raise OSError("Invalid response")
            wav = p.stdout.read(size)
            if len(wav) != size:
                raise OSError("Truncated audio")
            return 200, wav
        except (OSError, struct.error, ValueError):
            self.stop()
            return 503, b""
        finally:
            if timer:
                timer.cancel()
            self.lock.release()
