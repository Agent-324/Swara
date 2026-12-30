"""Exercise a foreground notebook using a synthetic guest over the real phone route."""

import asyncio
import io
import re
import wave

import host
import numpy as np
from aiohttp import ClientSession, WSMsgType


async def main():
    async with ClientSession() as client:
        async with client.get(host.ADMIN) as response:
            (link,) = re.findall('data-link="([^"]+)"', await response.text())
        url, token = link.split("/#")
        async with client.ws_connect(
            url.replace("https:", "wss:") + "/call", origin=url
        ) as ws:
            await ws.send_json(
                {
                    "token": token,
                    "consent": True,
                    "voice": True,
                    "notebook": True,
                    "lang": "ml",
                }
            )
            assert (await ws.receive_json())["type"] == "ready"
            print("Guest ready")
            assert (await ws.receive_json(timeout=90))["type"] == "connected"
            print("Paired")

            async def send():
                with wave.open(str(host.CACHE / "cloud/synthetic-2.wav")) as w:
                    pcm = w.readframes(w.getnframes())
                await asyncio.sleep(7)
                for start in range(0, len(pcm) + 25600, 2560):
                    await ws.send_bytes(pcm[start : start + 2560].ljust(2560, b"\0"))
                    await asyncio.sleep(0.08)

            task = asyncio.create_task(send())
            voice = False
            turns = set()
            while len(turns) < 2 or not voice:
                msg = await ws.receive(timeout=80)
                if msg.type == WSMsgType.TEXT:
                    obj = msg.json()
                    print(
                        obj["type"],
                        obj.get("target"),
                        obj.get("translation", obj.get("text", "")),
                    )
                    if obj["type"] == "line":
                        assert obj["translation"].strip()
                        turns.add(obj["target"])
                elif msg.type == WSMsgType.BINARY:
                    if msg.data[0] == 1:
                        with wave.open(io.BytesIO(msg.data[5:])) as w:
                            signal = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                            assert w.getframerate() == 24000 and signal.std() > 20
                            print("Translated audio", len(signal) / 24000)
                            voice = True
                else:
                    raise RuntimeError("Call ended early")
            await task
            await asyncio.sleep(7)


if __name__ == "__main__":
    asyncio.run(main())
