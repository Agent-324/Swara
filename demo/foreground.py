"""Two consenting callers. The host participates in the foreground notebook."""

import asyncio
import base64
import hashlib
import json
import re
import secrets
import struct
import sys
import time

import host
import numpy as np
from aiohttp import ClientSession, WSMsgType, web
from bridge import LANGS, Participant
from host import CACHE, HERE, PUBLIC, ROOT, Room, check_phones, site

sys.path.append(str(ROOT))
from speech_gate import Gate, load_detector


class Conversation(Room):
    def __init__(self, session, url):
        super().__init__(session)
        self.url = url
        self.voice = True
        self.detector = load_detector()
        if self.detector is None:
            raise RuntimeError("Missing Silero")

    async def dashboard(self, request):
        # Show only the guest invitation on the loopback dashboard.
        import copy

        view = copy.copy(self)
        view.tokens = [self.tokens[1]]
        response = await Room.dashboard(view, request)
        if response.content_type == "text/html":
            response.text = (
                response.text.replace("Caller 1", "Friend invite")
                .replace(
                    "Each person uses a different card. Scan the QR code on a phone or join here.",
                    "Join inside Colab. Share this one invite with your friend.",
                )
                .replace(
                    "Scan one code per phone.", "Share this code with your friend."
                )
            )
        return response

    async def call(self, request):
        host = request.path == "/notebook"
        if not host and request.headers.get("Origin") not in (self.url, PUBLIC):
            raise web.HTTPForbidden()
        if self.pending >= 6:
            raise web.HTTPTooManyRequests()
        ws = web.WebSocketResponse(heartbeat=25, max_msg_size=850000 if host else 4096)
        await ws.prepare(request)
        seat = 0 if host else 1
        self.pending += 1
        try:
            data = await ws.receive_json(timeout=12)
            if (
                not isinstance(data, dict)
                or data.get("token") != self.tokens[seat]
                or data.get("lang") not in LANGS
                or data.get("consent") is not True
                or data.get("voice") is not True
                or data.get("notebook") is not True
            ):
                await ws.close(
                    code=4001,
                    message=b"Use the current invitation and agree to AI voice.",
                )
                return ws
        except (ValueError, TypeError, TimeoutError):
            await ws.close()
            return ws
        finally:
            self.pending -= 1
        if seat in self.people:
            await ws.close(code=4002, message=b"Seat in use")
            return ws
        p = Participant(ws, data["lang"], True)
        p.waiting = {}
        self.people[seat] = p
        try:
            await ws.send_json({"type": "ready"})
            await self.pair(p)
            gate = Gate(self.detector, live_call=True)
            credit, stamp = 25, time.monotonic()
            async for msg in ws:
                if not p.peer:
                    continue
                if host and msg.type == WSMsgType.TEXT:
                    await self.result(p, json.loads(msg.data))
                    continue
                if msg.type != WSMsgType.BINARY or len(msg.data) != 2560:
                    break
                now = time.monotonic()
                credit = min(40, credit + (now - stamp) * 13) - 1
                stamp = now
                if credit < 0:
                    break
                p.number += 1
                p.frames.append((p.number, msg.data))
                await p.peer.ws.send_bytes(b"\0" + msg.data)
                pcm = np.frombuffer(msg.data, "<i2").astype("float32") / 32768
                for index, _, final in gate.feed(p.number, pcm):
                    if final:
                        await self.submit(p, gate.onset, index)
        except (ValueError, ConnectionError, KeyError, TypeError):
            pass
        finally:
            self.people.pop(seat, None)
            if p.peer:
                await p.peer.ws.close(code=4003, message=b"Other caller left")
            await ws.close()
        return ws

    async def submit(self, p, first, last):
        host = self.people[0]
        if p.lang == p.peer.lang:
            await p.ws.send_json(
                {"type": "notice", "text": "Choose different languages and rejoin."}
            )
            return
        if len(host.waiting) >= 4:
            await p.ws.send_json(
                {"type": "notice", "text": "Translation busy. Pause and repeat."}
            )
            return
        uid = secrets.token_hex(8)
        host.waiting[uid] = (p, first, last)
        await host.ws.send_json(
            {
                "type": "utterance",
                "uid": uid,
                "source": p.lang,
                "target": p.peer.lang,
                "pcm": base64.b64encode(p.phrase(first, last)).decode(),
            }
        )

    async def result(self, host, msg):
        p, first, last = host.waiting.pop(msg["uid"])
        if msg.get("error"):
            for user in (p, p.peer):
                await user.ws.send_json(
                    {
                        "type": "notice",
                        "text": "Could not translate. Try a shorter sentence or enable original audio.",
                    }
                )
            return
        line = {
            "type": "line",
            "onset": first,
            "last": last,
            "target": p.peer.lang,
            "text": msg["text"][:800],
            "translation": msg["translation"][:800],
        }
        await p.peer.ws.send_json(line)
        await p.ws.send_json(dict(line, mine=True))
        sound = base64.b64decode(msg["wav"], validate=True)
        if sound.startswith(b"RIFF"):
            await p.peer.ws.send_bytes(struct.pack("<BI", 1, last) + sound)
        else:
            await p.peer.ws.send_json(
                {"type": "notice", "text": "Voice unavailable. See caption."}
            )


def page():
    return (
        (HERE / "join.html")
        .read_text(encoding="utf8")
        .replace(
            "with the other caller and the host laptop for this test.",
            "with my partner and Google Colab via Cloudflare for live AI translation.",
        )
        .replace(
            "With both callers’ permission, you can replay originals and\n          translations until the call ends. Otherwise you get captions and the\n          original sound.",
            "This test uses AI-generated voice translations. Both callers must agree. Choose different languages.",
        )
        .replace(
            '!el("consent").checked || !token',
            '!el("consent").checked || !el("voice").checked || !token',
        )
        .replace(
            'el("consent").onchange = check;',
            'el("voice").onchange = el("consent").onchange = check;',
        )
        .replace("voice: s.voiceOK,", "voice: s.voiceOK, notebook: true,")
        .replace(
            "Translated speech and captions on.",
            "AI voice translation on · Pause between sentences.",
        )
    )


async def main(url):
    if not re.fullmatch(r"https://[a-z0-9-]+\.trycloudflare\.com", url):
        raise ValueError(
            "Supply the HTTPS Quick Tunnel origin without a trailing slash"
        )
    async with ClientSession() as session:
        room = Conversation(session, url)
        app = web.Application()

        async def guest(request):
            return web.Response(
                text=page(),
                content_type="text/html",
                headers={
                    "Cache-Control": "no-store",
                    "Referrer-Policy": "no-referrer",
                    "X-Frame-Options": "DENY",
                },
            )

        async def mic(request):
            return web.Response(
                text=(HERE / "mic.js").read_text(), content_type="text/javascript"
            )

        app.router.add_get("/", guest)
        app.router.add_get("/mic.js", mic)
        for path in ("/call", "/notebook"):
            app.router.add_get(path, room.call)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 8778).start()
        html, js = page().split("<script>")
        js = js.split("</script>")[0].replace(
            "location.hash.slice(1)", json.dumps(room.tokens[0])
        )
        js = js.replace(
            '(location.protocol === "https:" ? "wss://" : "ws://") +\n            location.host +\n            "/call"',
            json.dumps(url.replace("https:", "wss:") + "/notebook"),
        )
        js = js.replace(
            '"/mic.js"',
            "URL.createObjectURL(new Blob(["
            + json.dumps((HERE / "mic.js").read_text())
            + '],{type:"text/javascript"}))',
        )
        js = js.replace(
            'if (m.type === "ready")',
            (HERE / "foreground.js").read_text(encoding="utf8")
            + '\nif (m.type === "ready")',
        )
        bundle = CACHE / "Swara-call.json"
        bundle.write_text(
            json.dumps(
                {
                    "html": html[html.index("<style>") :],
                    "js": js,
                    "invite": url + "/#" + room.tokens[1],
                    "endpoint": url.replace("https:", "wss:") + "/notebook",
                }
            ),
            encoding="utf8",
        )
        template = (HERE / "call_cell.py").read_text(encoding="utf8")
        generated = CACHE / "Swara-call-cell.txt"
        generated.write_text(
            template.replace(
                "SESSION_HASH", hashlib.sha256(bundle.read_bytes()).hexdigest()
            ).replace("ROOM_ENDPOINT", url.replace("https:", "wss:") + "/notebook"),
            encoding="utf8",
        )
        admin = await site(room, True)
        room.phone_state = "checking"
        check = asyncio.create_task(check_phones(room))
        print("Call room ready", flush=True)
        try:
            await asyncio.wait_for(room.stop.wait(), 7200)
        except TimeoutError:
            pass
        finally:
            check.cancel()
            bundle.unlink(missing_ok=True)
            generated.unlink(missing_ok=True)
            for p in list(room.people.values()):
                await p.ws.close()
            await admin.cleanup()
            await runner.cleanup()


async def launch():
    """Keep the temporary public connection tied to this room's lifetime."""
    host.dependencies(False)
    async with ClientSession() as session:
        room = Room(session)
        child = await asyncio.create_subprocess_exec(
            *host.tunnel_command(False),
            cwd=ROOT,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        reader = asyncio.create_task(host.tunnel(room, child))
        try:
            for _ in range(250):
                if reader.done():
                    await reader
                    break
                if room.url != PUBLIC:
                    print("Open http://127.0.0.1:8779 for the friend invite.")
                    print(
                        "Upload .asr-panel/Swara-call.json to Colab and paste Swara-call-cell.txt into a new code cell after loading Swara."
                    )
                    await main(room.url)
                    return
                await asyncio.sleep(0.2)
            raise RuntimeError("No public tunnel was assigned.")
        finally:
            if child.returncode is None:
                child.terminate()
                await child.wait()
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1]) if len(sys.argv) > 1 else launch())
    except KeyboardInterrupt:
        pass
