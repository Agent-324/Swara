"""Single-room gateway. Only a valid owner request may initiate GPU work."""

import asyncio
import hashlib
import os
import re
import secrets
import time

import host
import modal_call
import voice_codec
from aiohttp import web
from desktop_worker import budget


class Service:
    def __init__(self, digest, backend, balance, warm, clock=time.monotonic):
        self.digest = digest
        self.backend = backend
        self.balance = balance
        self.warm = warm
        self.clock = clock
        self.room = None
        self.task = None
        self.lock = asyncio.Lock()
        self.problem = None
        self.credit = None
        self.deadline = self.last = 0

    def state(self):
        room = self.room
        result = {"state": "off", "credit": self.credit}
        if self.problem:
            result["problem"] = self.problem
        if room:
            result.update(
                state="ready" if room.ready else "starting",
                seconds=max(0, int(self.deadline - self.clock())),
                callers=len(room.people),
            )
            if room.ready:
                result.update(owner=room.tokens[0], guest=room.tokens[1])
        return result

    async def prepare(self, room):
        try:
            async with asyncio.timeout(240):
                await self.warm()
            if self.room is room:
                self.last = self.clock()
                room.ready = True
        except Exception as exc:  # noqa: BLE001 - release the room on any remote error
            print("Warmup failed", type(exc).__name__)
            if self.room is room:
                self.room = None
                self.problem = "Voice startup failed. Try again later."

    async def stop(self):
        room, self.room = self.room, None
        if room:
            room.ready = False
            room.tokens.clear()
            if self.task and not self.task.done():
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
            await asyncio.gather(
                *(
                    p.ws.close(code=4000, message=b"Room ended")
                    for p in list(room.people.values())
                ),
                return_exceptions=True,
            )

    async def expire(self):
        async with self.lock:
            if self.room and (
                self.clock() >= self.deadline
                or (self.room.ready and self.clock() - self.last >= 180)
            ):
                await self.stop()

    async def control(self, request):
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or not secrets.compare_digest(
            hashlib.sha256(auth[7:].encode()).hexdigest(), self.digest
        ):
            raise web.HTTPForbidden()
        action = request.match_info["action"]
        async with self.lock:
            if action == "stop":
                await self.stop()
                self.problem = None
            elif action == "start" and self.room is None:
                try:
                    self.credit = await asyncio.wait_for(self.balance(), 12)
                except Exception as exc:  # noqa: BLE001 - fail closed on all billing errors
                    print("Credit check failed", type(exc).__name__)
                    return web.json_response(
                        {
                            "state": "off",
                            "problem": "Cannot verify free credit headroom. Start blocked.",
                        },
                        status=503,
                    )
                self.problem = None
                room = self.room = host.Room(None)
                room.voice = True
                room.cloud = self.backend
                self.last = self.clock()
                self.deadline = self.last + 1800
                self.task = asyncio.create_task(self.prepare(room))
            return web.json_response(self.state())

    async def call(self, request):
        room = self.room
        if not room or not room.ready:
            raise web.HTTPGone()
        origin = request.headers.get("Origin", "")
        if not re.fullmatch(r"https://[a-z0-9-]+(?:\.[a-z0-9-]+)?\.modal\.run", origin):
            raise web.HTTPForbidden()
        if os.getenv("SWARA_SITE") and origin != os.environ["SWARA_SITE"]:
            raise web.HTTPForbidden()
        # The invitation is authenticated in the first WebSocket frame.
        room.url = origin
        return await room.call(request)

    async def lifespan(self, app):
        async def watch():
            while True:
                await asyncio.sleep(2)
                await self.expire()

        task = asyncio.create_task(watch())
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await self.stop()

    def application(self):
        async def asset(request):
            if request.path == "/mic.js":
                return web.Response(
                    body=(host.HERE / "mic.js").read_bytes(),
                    content_type="application/javascript",
                )
            return web.Response(text=phone_page(), content_type="text/html")

        app = web.Application(middlewares=[host.protect], client_max_size=4096)
        app.cleanup_ctx.append(self.lifespan)
        app.router.add_get("/", asset)
        app.router.add_get("/mic.js", asset)
        app.router.add_get("/call", self.call)
        app.router.add_post("/control/{action:start|status|stop}", self.control)
        return app


def phone_page():
    return (
        modal_call.Backend.page()
        .replace("Modal via Cloudflare", "Modal")
        .replace(
            "Audio and captions travel through Cloudflare to the host laptop.",
            "Audio and captions are processed on Modal.",
        )
        .replace("Remote callers connect through Cloudflare.", "The call uses Modal.")
    )


def main():
    import modal

    worker = modal.Cls.from_name(os.environ["SWARA_APP"], "Engine")()

    async def balance():
        def query():
            w = modal.Workspace.from_context()
            w.hydrate()
            return budget(w.billing.summary())

        return await asyncio.to_thread(query)

    def stream(pcm, source, target):
        service.last = service.clock()
        return worker.turn.remote_gen.aio(
            voice_codec.compress(pcm, 16000), source, target, True, False, True
        )

    async def warm():
        # Exercise the same private calls used for the first interpreted
        # section before indicating readiness. Both modes share these models.
        sample = modal_call.sample()
        packet = modal_call.interpret.PACKET
        data = voice_codec.compress(sample + bytes(-len(sample) % packet), 16000)
        _, line = await worker.review.remote.aio(data, "en", "ml", [], True, None)
        audio = await worker.say.remote.aio(data, line)
        modal_call.verify([line, voice_codec.decode_voice(audio)])

    service = Service(
        os.environ["SWARA_HASH"], modal_call.Backend(stream), balance, warm
    )
    service.backend.worker = worker
    service.backend.touch = lambda: setattr(service, "last", service.clock())
    web.run_app(service.application(), host="0.0.0.0", port=8080, access_log=None)


if __name__ == "__main__":
    main()
