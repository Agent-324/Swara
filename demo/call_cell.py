# @title Swara · Live two-person call · Keep this cell visible
import base64
import hashlib
import io
import json
import wave
from pathlib import Path

from google.colab import output
from IPython.display import JSON, Javascript, display

from translation import live


def open_swara_call(swara):
    raw = Path("/content/Swara-call.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "SESSION_HASH":
        raise ValueError("Use the matching session file.")
    ui = json.loads(raw)

    def turn(data, source, target):
        try:
            if len(data) > 450000:
                raise ValueError("Long input")
            pcm = base64.b64decode(data, validate=True)
            if not 6400 <= len(pcm) <= 320000 or len(pcm) % 2:
                raise ValueError("Invalid speech duration")
            clip = io.BytesIO()
            with wave.open(clip, "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(pcm)
            result, voice = swara.process(clip.getvalue(), source, target)
            return JSON(dict(**result, wav=base64.b64encode(voice).decode()))
        except (
            RuntimeError,
            ValueError,
            OSError,
            IndexError,
            KeyError,
            AssertionError,
        ) as exc:
            return JSON({"error": type(exc).__name__})

    if swara.mt.state != "ready" or not hasattr(swara, "voice") or not live.probe():
        raise RuntimeError("Load the speech models first.")
    swara.mt.model.timeout = 60
    output.register_callback("swara.turn", turn)
    print(
        "Models ready. Share the guest QR from http://127.0.0.1:8779 only with your partner."
    )
    display(
        Javascript(
            """
    (async()=>{
      const panel = document.createElement('div'); document.body.appendChild(panel);
      panel.textContent='Checking call link…';
      try {
        const probe=new WebSocket('ROOM_ENDPOINT');
        await new Promise((resolve,reject)=>{probe.onopen=resolve;probe.onerror=reject;setTimeout(reject,9000)});
        probe.close();
      } catch {panel.textContent='Cannot reach the call link.';return;}
      if (!navigator.mediaDevices?.getUserMedia) {panel.textContent='Microphone unavailable in this browser.';return;}
      panel.innerHTML="""
            + json.dumps(ui["html"])
            + ";\n"
            + ui["js"]
            + "\n})();"
        )
    )


open_swara_call(swara)  # noqa: F821
