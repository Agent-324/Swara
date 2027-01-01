"""Real Modal phone control and WebSocket check. Sends only synthetic audio."""

import asyncio
import time
from pathlib import Path

import voice_codec
from aiohttp import ClientSession, ClientTimeout, WSMsgType
from check_modal import play
from modal_call import sample

CACHE = Path(__file__).resolve().parents[1] / ".asr-panel"


async def check():
    url = (CACHE / "mobile-url.txt").read_text().strip()
    code = (CACHE / "mobile-owner.txt").read_text().strip()
    async with ClientSession(timeout=ClientTimeout(total=75)) as client:

        async def control(action, key=code, expected=200):
            async with client.post(
                url + "/control/" + action,
                headers={"Authorization": "Bearer " + key},
                allow_redirects=False,
            ) as resp:
                print(action, resp.status, flush=True)
                if resp.status != expected:
                    if resp.content_type == "application/json":
                        print((await resp.json()).get("problem"))
                    raise RuntimeError("Unexpected control response")
                if expected == 200:
                    return await resp.json()

        async def seat(token, lang):
            ws = await client.ws_connect(
                url.replace("https:", "wss:") + "/call", origin=url, heartbeat=15
            )
            await ws.send_json(
                {
                    "token": token,
                    "lang": lang,
                    "consent": True,
                    "voice": True,
                    "cloud": "Modal",
                    "flac": True,
                }
            )
            return ws

        await control("start", "invalid", 403)
        assert (await control("status"))["state"] == "off"
        try:
            state = await control("start")
            async with asyncio.timeout(260):
                while state["state"] == "starting":
                    await asyncio.sleep(4)
                    state = await control("status")
            assert state["state"] == "ready", state.get("problem")
            print("Ready. Estimated credit", state["credit"])
            await control("stop", state["guest"], 403)
            a = await seat(state["owner"], "en")
            b = await seat(state["guest"], "ml")
            for ws in (a, b):
                for action in ("ready", "connected"):
                    assert (await ws.receive_json(timeout=10))["type"] == action
            pcm = sample()
            for sender, listener in [(a, b), (b, a)]:
                times = []
                sending = asyncio.create_task(play(sender, pcm, times))
                caption = False
                try:
                    async with asyncio.timeout(70):
                        while True:
                            msg = await listener.receive()
                            if msg.type == WSMsgType.TEXT:
                                data = msg.json()
                                if data["type"] == "line" and not data.get("mine"):
                                    print(
                                        "Synthetic",
                                        data["text"],
                                        "→",
                                        data["translation"],
                                    )
                                    caption = True
                                if data["type"] == "notice":
                                    raise RuntimeError(data["text"])
                            elif msg.type == WSMsgType.BINARY:
                                if msg.data[0] == 0:
                                    continue
                                assert caption
                                sound = msg.data[5:]
                                if sound.startswith(b"fLaC"):
                                    sound = voice_codec.decode_voice(sound)
                                from modal_call import verify

                                pcm = verify([data, sound], data["target"])
                                print(
                                    "Voice received",
                                    round(
                                        time.monotonic() - times[data["last"] - 1], 2
                                    ),
                                    "s",
                                )
                                break
                            else:
                                raise RuntimeError("Disconnected")
                finally:
                    await sending
        finally:
            assert (await control("stop"))["state"] == "off"
            assert (await control("status"))["state"] == "off"
            print("Room off")
        async with client.get(url + "/call", headers={"Origin": url}) as rejected:
            assert rejected.status == 410
        print("Closed room rejects connections")


if __name__ == "__main__":
    asyncio.run(check())
