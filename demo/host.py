"""Run Swara locally and offer two temporary browser seats via a Quick Tunnel."""

import argparse
import asyncio
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / ".asr-panel"
DEPS = CACHE / "demo-deps"
BIN = CACHE / "cloudflared.exe"
RELEASE = "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-windows-amd64.exe"
CHECKSUM = "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264"
PUBLIC = "http://127.0.0.1:8778"
ADMIN = "http://127.0.0.1:8779"


def require_call_workspace():
    if (ROOT / ".swara-agent").exists():
        raise SystemExit("Use the main Swara checkout for live calls and deployments.")


def dependencies(local):
    require_call_workspace()
    CACHE.mkdir(exist_ok=True)
    if not all((DEPS / pkg).is_dir() for pkg in ("aiohttp", "segno")):
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("Install uv for first-time demo setup.")
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(DEPS),
                "-r",
                str(HERE / "requirements.txt"),
            ],
            check=True,
        )
    if not local:
        if not BIN.exists():
            print("Downloading Cloudflare's Windows tunnel client...")
            with urlopen(RELEASE, timeout=50) as response:
                binary = response.read()
            if hashlib.sha256(binary).hexdigest() != CHECKSUM:
                raise RuntimeError("Tunnel download failed integrity check.")
            BIN.write_bytes(binary)
        if hashlib.sha256(BIN.read_bytes()).hexdigest() != CHECKSUM:
            raise RuntimeError(
                "Unexpected cloudflared build. Check the local executable."
            )


sys.path.insert(0, str(DEPS))
if __name__ == "__main__":
    dependencies("--local" in sys.argv or "--backup" in sys.argv)

import segno
from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from bridge import LANGS, ORIGIN, Participant, post


class Room:
    cloud = None
    lifetime = 7200

    def __init__(self, session, classroom=None):
        self.classroom = classroom
        self.session = session
        self.tokens = [secrets.token_urlsafe(24) for _ in range(2)]
        self.people = {}
        self.lock = asyncio.Lock()
        self.url = PUBLIC
        self.voice = False
        self.ready = False
        self.stop = asyncio.Event()
        self.shutdown_token = secrets.token_urlsafe(24)
        self.pending = 0
        self.phone_state = "local"
        self.provider = "Cloudflare"

    async def call(self, request):
        if request.headers.get("Origin") not in {PUBLIC, self.url}:
            raise web.HTTPForbidden()
        if self.pending >= 8:
            raise web.HTTPTooManyRequests()
        tap = bool(self.classroom and self.provider == "localhost.run")
        ws = web.WebSocketResponse(
            heartbeat=45 if tap else 20,
            max_msg_size=130000 if tap else 4096,
            compress=False,
        )
        await ws.prepare(request)
        self.pending += 1
        try:
            auth = await ws.receive(timeout=25 if tap else 6)
            if auth.type != WSMsgType.TEXT or len(auth.data) > 4096:
                return ws
            data = json.loads(auth.data)
            if (
                not isinstance(data, dict)
                or data.get("token") not in self.tokens
                or data.get("lang") not in LANGS
                or data.get("consent") is not True
                or (
                    self.cloud
                    and (data.get("voice") is not True or data.get("cloud") != "Modal")
                )
                or (self.classroom and data.get("classroom") is not True)
            ):
                await ws.close(code=4001, message=b"Invalid invitation")
                return ws
            seat = self.tokens.index(data["token"])
        except (TimeoutError, ValueError, RecursionError):
            await ws.close(code=4001, message=b"Invalid invitation")
            return ws
        finally:
            self.pending -= 1
        if not self.ready or seat in self.people:
            await ws.close(code=4002, message=b"Seat in use or host not ready")
            return ws
        if self.cloud:
            person = self.cloud.caller(ws, data["lang"])
            person.flac = data.get("flac") is True
            person.pilot = data.get("interpret") is True
        elif self.classroom:
            person = self.classroom.caller(ws, data["lang"], data.get("review") is True)
            person.tap = tap
        else:
            person = Participant(
                ws, data["lang"], data.get("voice") is True and self.voice
            )
        self.people[seat] = person
        try:
            await person.run(self.session, self.lock, self.pair)
        except (OSError, ClientError, ValueError, TimeoutError) as exc:
            print("Connection ended:", type(exc).__name__)
        finally:
            if self.classroom:
                self.classroom.clear()
            self.people.pop(seat, None)
            if person.peer is not None:
                await person.peer.ws.close(code=4003, message=b"Other caller left")
            await ws.close()
        return ws

    async def pair(self, person):
        person.ready = True
        if len(self.people) != 2 or not all(
            p.ready and not p.ws.closed for p in self.people.values()
        ):
            return
        a, b = self.people.values()
        if a.peer or b.peer:
            return
        a.peer, b.peer = b, a
        pilot = bool(
            getattr(self.cloud, "worker", None)
            and getattr(self.people[0], "pilot", False)
            and {a.lang, b.lang} == {"en", "ml"}
        )
        a.simul = b.simul = pilot
        for user in (a, b):
            await user.ws.send_json(
                {
                    "type": "connected",
                    "interpret": pilot,
                    "lang": user.peer.lang,
                    "voice": a.voice and b.voice,
                    "review": bool(self.classroom and a.review and b.review),
                    "tap": getattr(user, "tap", False),
                }
            )

    async def dashboard(self, request):
        if request.host != "127.0.0.1:8779":
            raise web.HTTPForbidden()
        if request.path == "/phones":
            return web.json_response({"state": self.phone_state})
        if request.method == "POST":
            if (
                request.headers.get("Origin") != ADMIN
                or request.headers.get("X-Stop") != self.shutdown_token
            ):
                raise web.HTTPForbidden()
            self.stop.set()
            return web.Response(text="Stopped")
        cards = []
        for n, token in enumerate(self.tokens, 1):
            link = self.url + "/#" + token
            qr = segno.make(link, micro=False).png_data_uri(scale=6)
            phone = self.url != PUBLIC
            image = f'<img alt="Invite for caller {n}" src="{qr}">' if phone else ""
            copy = (
                f'<button data-link="{html.escape(link)}">Copy invite</button>'
                if phone
                else ""
            )
            cards.append(
                f'<article><h2>Caller {n}</h2>{image}<a href="{PUBLIC}/#{token}" target="_blank" rel="noreferrer">Join on this device</a>{copy}</article>'
            )
        page = (
            (HERE / "host.html")
            .read_text(encoding="utf8")
            .replace("ROOM_CARDS", "".join(cards))
            .replace("STOP_TOKEN", self.shutdown_token)
            .replace("PHONE_STATE", self.phone_state)
        )
        page = page.replace(
            "<!--REVIEW-->", self.classroom.panel(self.url) if self.classroom else ""
        )
        page = page.replace(
            "VOICE_MODE",
            "CPU · Phone playback"
            if self.classroom
            else ("Voice ready" if self.voice else "Captions only"),
        ).replace(
            "NETWORK_MODE",
            "Laptop only" if self.url == PUBLIC else "HTTPS · " + self.provider,
        )
        if self.cloud:
            page = page.replace("two hours", "30 minutes").replace(
                "Voice ready", "Modal · Voice ready"
            )
        return web.Response(text=page, content_type="text/html")


@web.middleware
async def protect(request, handler):
    response = await handler(request)
    if not response.prepared:
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Permissions-Policy": "camera=(), microphone=(self)",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self' wss: ws:; frame-ancestors 'none'; base-uri 'none'",
            }
        )
    return response


async def site(room, admin):
    app = web.Application(middlewares=[protect], client_max_size=4096)
    if admin:
        app.router.add_get("/", room.dashboard)
        app.router.add_get("/phones", room.dashboard)
        app.router.add_post("/stop", room.dashboard)
    else:

        async def asset(request):
            filename = "join.html" if request.path == "/" else "mic.js"
            body = (HERE / filename).read_bytes()
            if filename == "join.html" and room.cloud:
                body = room.cloud.page().encode("utf8")
            if filename == "join.html" and room.classroom:
                body = body.replace(
                    b"const classroom = false;", b"const classroom = true;"
                )
            if filename == "join.html":
                body = body.replace(b"Cloudflare", room.provider.encode("ascii"))
            return web.Response(
                body=body,
                content_type="text/html"
                if filename == "join.html"
                else "text/javascript",
                charset="utf-8",
            )

        app.router.add_get("/", asset)
        app.router.add_get("/mic.js", asset)
        app.router.add_get("/call", room.call)
        if room.classroom:
            app.router.add_post("/review", room.classroom.review)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 8779 if admin else 8778).start()
    return runner


async def warm(session, child):
    for i in range(150):
        if child and child.returncode is not None:
            raise RuntimeError(
                "Swara exited during startup. Check port 8765 and model installation."
            )
        try:
            async with session.get(ORIGIN + "/engines") as r:
                engines = await r.json()
            async with session.get(ORIGIN + "/translation") as r:
                state = (await r.json())["state"]
            if engines["gama"] and engines["filtered"] and state == "ready":
                print("Gama and Bodhan ready. Warming DhVaani...")
                try:
                    await post(session, "/voice/start", b"", 100)
                    return True
                except (OSError, ClientError, TimeoutError):
                    print(
                        "Voice unavailable. Original audio and captions are still enabled."
                    )
                    return False
        except (TimeoutError, OSError):
            pass
        await asyncio.sleep(1)
    raise RuntimeError(
        "Recognition or translation did not start. Check the Swara installation."
    )


async def tunnel(room, child):
    link = None
    while line := await child.stdout.readline():
        if room.provider == "localhost.run":
            match = re.search(rb"https://[a-z0-9-]+\.(?:app\.)?lhr\.life\b", line)
            if match:
                room.url = match[0].decode()
                break
            continue
        match = re.search(rb"https://[a-z0-9-]+\.trycloudflare\.com\b", line)
        if match:
            link = match[0].decode()
        if link and b"Registered tunnel connection" in line:
            room.url = link
            break
    else:
        raise RuntimeError(
            "Cloudflare could not create a link. Try another network or --local."
        )
    async for _ in child.stdout:
        pass


def tunnel_command(backup):
    if not backup:
        return [
            str(BIN),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--url",
            PUBLIC,
        ]
    # Use only the anonymous tunnel. Never offer personal identities or forward the agent.
    return [
        "ssh.exe",
        "-F",
        "none",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=.asr-panel/localhost-run-known-hosts",
        "-o",
        "IdentityFile=none",
        "-o",
        "IdentityAgent=none",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=20",
        "-R",
        "80:127.0.0.1:8778",
        "nokey@localhost.run",
    ]


async def check_phones(room):
    # Quick Tunnel DNS may take several minutes. Keep the local seats usable.
    while not room.stop.is_set():
        try:
            async with room.session.get(
                room.url + "/mic.js",
                allow_redirects=False,
                timeout=ClientTimeout(total=12),
            ) as r:
                if r.status == 200 and "call-mic" in await r.text():
                    room.phone_state = "ready"
                    print("Phone link verified. Scan the QR codes.")
                    return
        except (TimeoutError, ClientError, UnicodeError):
            pass
        await asyncio.sleep(10)


async def main(args, cloud_worker=None):
    child = cloud = site1 = site2 = reader = checker = None
    desktop = getattr(cloud_worker, "desktop", None)
    async with ClientSession(timeout=ClientTimeout(total=4)) as session:
        room = Room(session)
        try:
            if cloud_worker:
                room.cloud = cloud_worker
                room.lifetime = 1800
                room.voice = True
            elif args.classroom:
                os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
                sys.path.extend([str(ROOT), str(CACHE / "mt/deps")])
                from classroom import Classroom

                print("Loading CPU speech recognition and translation...")
                room.classroom = Classroom()
                print("CPU ready. Colab review is optional.")
            else:
                try:
                    async with session.get(ORIGIN + "/engines") as r:
                        if "gama" not in await r.json():
                            raise RuntimeError("Port 8765 is busy")
                    print("Using existing Swara server.")
                except OSError:
                    child = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "server.py",
                        "--demo-child",
                        cwd=ROOT,
                        stdin=subprocess.PIPE,
                        env={
                            k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"
                        },
                    )
                print("Starting the local models. This can take a minute...")
                room.voice = await warm(session, child)
            room.ready = True
            site1 = await site(room, False)
            if not args.local:
                if args.backup:
                    room.provider = "localhost.run"
                cloud = await asyncio.create_subprocess_exec(
                    *tunnel_command(args.backup),
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                reader = asyncio.create_task(tunnel(room, cloud))
                for _ in range(150):
                    if desktop and desktop.stop.is_set():
                        return
                    if reader.done():
                        await asyncio.gather(reader, return_exceptions=True)
                        break
                    if room.url != PUBLIC:
                        break
                    await asyncio.sleep(0.2)
                if room.url == PUBLIC or reader.done():
                    if cloud.returncode is None:
                        cloud.terminate()
                        await cloud.wait()
                    await asyncio.gather(reader, return_exceptions=True)
                    cloud = reader = None
                    room.url = PUBLIC
                    print(
                        "No HTTPS link. Local seats are available. Try a hotspot and restart for phones."
                    )
                else:
                    room.phone_state = "checking"
                    checker = asyncio.create_task(check_phones(room))
            site2 = await site(room, True)
            print(
                "Open "
                + ADMIN
                + f" on this laptop. Two seats, expires in {room.lifetime // 60} minutes. Ctrl+C to stop."
            )
            if not args.no_browser:
                webbrowser.open(ADMIN)
            deadline = time.monotonic() + room.lifetime
            while not room.stop.is_set() and time.monotonic() < deadline:
                if desktop:
                    if desktop.stop.is_set():
                        break
                    desktop.update(room, deadline)
                if cloud and cloud.returncode is not None:
                    print(
                        "Phone link ended. Restart for fresh links. Local seats still available."
                    )
                    if checker:
                        checker.cancel()
                    room.url = PUBLIC
                    room.phone_state = "local"
                    cloud = None
                if child and child.returncode is not None:
                    raise RuntimeError("Local model server stopped.")
                await asyncio.sleep(0.5)
        finally:
            room.ready = False
            if checker:
                checker.cancel()
                await asyncio.gather(checker, return_exceptions=True)
            if cloud and cloud.returncode is None:
                cloud.terminate()
                await cloud.wait()
            if reader:
                await asyncio.gather(reader, return_exceptions=True)
            for user in list(room.people.values()):
                await user.ws.close()
            for runner in (site1, site2):
                if runner:
                    await runner.cleanup()
            if child and child.returncode is None:
                child.stdin.close()
                await child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--classroom", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
