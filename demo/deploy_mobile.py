"""Deploy a CPU call gateway and private, on-demand GPU. Never upload the checkout."""

import hashlib
import secrets
import sys

import host
import modal_call
from desktop_worker import budget

APP = "swara-phone"
CACHE = host.CACHE


def deploy():
    host.require_call_workspace()
    import modal

    if "--zero-spend-verified" not in sys.argv:
        raise SystemExit(
            "Check Starter plan, $0 spend limit and credits before deploying."
        )
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if (
        workspace.name
        != (CACHE / "swara-workspace.txt").read_text(encoding="utf-8-sig").strip()
    ):
        raise RuntimeError("Unexpected Modal workspace")
    print("Estimated credits", budget(workspace.billing.summary()))
    modal_call.verify_pack()
    key = CACHE / "mobile-owner.txt"
    if not key.exists():
        key.write_text(secrets.token_hex(12), encoding="ascii")
    code = key.read_text(encoding="ascii").strip()
    if len(code) != 24:
        raise RuntimeError("Invalid pairing code")
    digest = hashlib.sha256(code.encode()).hexdigest()
    app = modal.App(APP)
    modal_call.make_worker(modal, app, mobile=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "aiohttp>=3.12,<4",
            "numpy<2.3",
            "segno",
            "onnxruntime",
            "soundfile",
            "modal==1.7.1",
        )
        .workdir("/gateway")
    )
    for name in (
        "demo/mobile.py",
        "demo/interpret.py",
        "demo/host.py",
        "demo/bridge.py",
        "demo/foreground.py",
        "demo/quick_replies.py",
        "demo/modal_call.py",
        "demo/voice_codec.py",
        "demo/desktop_worker.py",
        "demo/join.html",
        "demo/mic.js",
        "colab/build.py",
        "colab/private_pack.py",
        "speech_gate.py",
    ):
        image = image.add_local_file(host.ROOT / name, "/gateway/" + name)
    detector = next(
        (host.ROOT / ".venv").glob("**/faster_whisper/assets/silero_vad_v6.onnx")
    )
    image = image.add_local_file(
        detector, "/gateway/.venv/faster_whisper/assets/silero_vad_v6.onnx"
    )
    image = image.add_local_file(
        CACHE / "Swara-colab-synthetic-test.wav",
        "/gateway/.asr-panel/Swara-colab-synthetic-test.wav",
    )

    site_file = CACHE / "mobile-url.txt"
    expected = (
        site_file.read_text(encoding="ascii").strip() if site_file.exists() else ""
    )

    @app.function(
        image=image,
        serialized=True,
        include_source=False,
        env={"SWARA_HASH": digest, "SWARA_APP": APP, "SWARA_SITE": expected},
        cpu=1,
        memory=1024,
        max_containers=1,
        min_containers=0,
        scaledown_window=120,
        timeout=2100,
    )
    @modal.concurrent(max_inputs=12)
    @modal.web_server(8080, startup_timeout=60, label="swara-phone")
    def gateway():
        import subprocess
        import sys

        subprocess.Popen([sys.executable, "-u", "/gateway/demo/mobile.py"])

    with modal.enable_output():
        app.deploy()
    url = gateway.get_web_url()
    if not url or not url.endswith(".modal.run"):
        raise RuntimeError("Missing phone URL")
    site_file.write_text(url, encoding="ascii")
    if expected != url:
        print("Repeat deployment once to pin the new gateway origin.")
    print("Swara mobile gateway deployed", url)


if __name__ == "__main__":
    deploy()
