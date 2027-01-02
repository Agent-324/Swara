"""Build an offline, read-only listening page from the synthetic gateway tests."""

import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import soundfile as sf

folder = Path(__file__).resolve().parents[1] / ".asr-panel/interpret"

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swara · Listening comparison</title>
<style>
* {box-sizing:border-box}
body {font:16px/1.55 system-ui;background:#f3f7f5;color:#123932;margin:32px auto;padding:0 18px;max-width:980px}
h1,h2,h3,p {margin:0 0 .6rem}
h1 {letter-spacing:-1px;font-size:clamp(27px,4vw,38px)}
h2 {margin-top:2rem}
nav {color:#14735e;font-size:13px;font-weight:bold;letter-spacing:2px;margin-bottom:12px}
section {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:14px}
article {padding:18px;background:white;border-radius:14px;border:1px solid #cee0da}
article.pilot {border-top:4px solid #15725f}
audio {width:100%;margin:8px 0}
aside {padding:12px 16px;background:#e3eeea;border-radius:12px;margin-bottom:12px}
small,summary {color:#226757}
summary,button {cursor:pointer;font:inherit}
button {background:#e9f4ee;color:#155c4e;border:0;border-radius:6px;padding:6px 10px}
li {padding:.8rem 0;border-bottom:1px solid #dfeae7}
ol {padding:0;list-style:none}
</style>
<nav>SWARA &nbsp; / &nbsp; PHASE 1</nav>
<h1>Compare the same call in both modes</h1>
<p>Both source voices are synthetic. Listen for missed words, unnatural joins, changes in voice and misplaced pauses. These samples cannot establish how well Swara preserves a real person's identity or emotions.</p>
<small>Playback starts at the first returned clip. Gaps between clips use measured receipt times. Times exclude phone decoding and speaker output. Choose any timestamp to hear that section.</small>
"""


def panel(stem):
    result = json.loads((folder / f"{stem}.json").read_text(encoding="utf8"))
    lines = result["lines"]
    pilot = stem.endswith("pilot")
    start = lines[0]["received"]
    chunks = []
    parts = []
    cursor = 0
    for row in lines:
        sound, rate = sf.read(folder / f"{stem}-{row['last']}.wav", dtype="int16")
        if rate != 24000:
            raise ValueError("Expected 24 kHz")
        gap = max(0, round((row["received"] - start) * rate) - cursor)
        chunks.append(np.zeros(gap, dtype=np.int16))
        cursor += gap
        parts.append(
            f'<li><button data-time="{cursor / rate:.4f}">▶ {cursor / rate:.1f} s</button> {escape(row["text"])}<br><b>{escape(row["translation"])}</b></li>'
        )
        chunks.append(sound)
        cursor += len(sound)
    sf.write(folder / f"{stem}.playback.wav", np.concatenate(chunks), 24000)
    return f"""<article class="{"pilot" if pilot else "whole"}">
    <h3>{"Simultaneous pilot" if pilot else "Whole turn"}</h3>
    <b>{start:.1f} s</b> to first audio · {len(lines)} sections<br>
    Estimated finish at {start + cursor / 24000:.1f} s
    <audio controls preload="metadata" src="{stem}.playback.wav"></audio>
    <details><summary>Source and translated captions</summary><ol>{"".join(parts)}</ol></details></article>"""


def build(seconds):
    html = PAGE
    for lang, title in [("en", "English → Malayalam"), ("ml", "Malayalam → English")]:
        prefix = f"{lang}-{seconds}"
        html += f'<h2>{title}</h2><aside>Source recording<audio controls preload="metadata" src="{prefix}-pilot.input.wav"></audio></aside><section>'
        html += panel(prefix + "-whole") + panel(prefix + "-pilot") + "</section>"
    html += """<script>
    document.addEventListener("play",event=>{
      for(const audio of document.querySelectorAll("audio")) if(audio!==event.target) audio.pause();
    },true);
    for(const button of document.querySelectorAll("button")) button.onclick=()=>{
      const audio=button.closest("article").querySelector("audio");
      audio.currentTime=Number(button.dataset.time);audio.play();
    };
    </script></html>"""
    (folder / "compare.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build(int(sys.argv[1]))
