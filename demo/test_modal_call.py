"""Phone protocol tests. No credentials, GPU or caller recordings."""

import asyncio
import unittest
from unittest.mock import Mock, patch

import host
import modal_call
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from quick_replies import suggest
from spoken_time import spoken_hours


class CloudTest(unittest.IsolatedAsyncioTestCase):
    def test_replies(self):
        for message in [
            "Can you hear me?",
            "കേൾക്കുന്നുണ്ടോ?",
            "என் குரல் கேட்கிறதா?",
            "मेरी आवाज़ आ रही है?",
        ]:
            self.assertEqual(suggest(message), ("yes", "no"))
        for message in ["", "The library is closing.", "What is the time?", "1234"]:
            self.assertFalse(suggest(message))

    def test_clock_pronunciation(self):
        self.assertEqual(spoken_hours("ഇന്ന് 4 മണിക്ക്"), "ഇന്ന് നാല് മണിക്ക്")
        self.assertEqual(spoken_hours("12மணி 6 बजे"), "பன்னிரண்டு மணி छह बजे")
        self.assertEqual(spoken_hours("14 മണി 2:10 बजे"), "14 മണി 2:10 बजे")

    async def asyncSetUp(self):
        self.room = host.Room(None)
        self.room.ready = True
        self.events = []
        self.resume = asyncio.Event()

        async def stream(pcm, source, target):
            self.events.append((source, target, len(pcm)))
            yield {"text": "hello", "translation": "ഹലോ"}
            await self.resume.wait()
            if source == "ml":
                raise RuntimeError("mock decoder failure")
            yield b"RIFFtest"

        with patch.object(modal_call, "load_detector", return_value=Mock()):
            self.room.cloud = modal_call.Backend(stream)
        app = web.Application()
        app.router.add_get("/call", self.room.call)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def join(self, seat, **options):
        ws = await self.client.ws_connect("/call", origin=self.room.url)
        self.addAsyncCleanup(ws.close)
        data = {
            "lang": ("en", "ml")[seat],
            "consent": True,
            "voice": True,
            "cloud": "Modal",
            "token": self.room.tokens[seat],
        }
        await ws.send_json(data | options)
        return ws

    async def test_permissions(self):
        self.assertIn("Modal via Cloudflare", self.room.cloud.page())
        for args in [{"cloud": None}, {"voice": False}, {"consent": False}]:
            ws = await self.join(0, **args)
            self.assertEqual((await ws.receive(timeout=2)).data, 4001)
        self.assertFalse(self.events)

    async def test_bidirectional(self):
        class Gate:
            def __init__(self, *args, **kwargs):
                self.onset = 1
                self.strong = 4

            def feed(self, i, pcm):
                yield i, pcm, i == 4

        with patch.object(modal_call, "Gate", Gate):
            a, b = await self.join(0), await self.join(1)
            for ws in (a, b):
                for status in ("ready", "connected"):
                    self.assertEqual((await ws.receive_json(timeout=2))["type"], status)
            for source, target in ((a, b), (b, a)):
                for _ in range(4):
                    await source.send_bytes(bytes(2560))
                    self.assertEqual(await target.receive_bytes(timeout=2), bytes(2561))
                self.assertTrue((await source.receive_json(timeout=2))["mine"])
                line = await target.receive_json(timeout=2)
                self.assertEqual(line["translation"], "ഹലോ")
                self.resume.set()
                if source is a:
                    self.assertEqual(
                        (await target.receive_bytes(timeout=2))[5:], b"RIFFtest"
                    )
                    (code,) = line["replies"]
                    self.assertEqual(line["replies"][code], "ഹലോ!")
                    await target.send_str("reply:4:other")
                    await target.send_str(code)
                    await target.send_str(code)
                    received = await source.receive_json(timeout=2)
                    self.assertEqual(received["type"], "quick")
                    self.assertEqual(received["translation"], "Hello!")
                    self.assertTrue((await target.receive_json(timeout=2))["mine"])
                else:
                    self.assertIn(
                        "Voice unavailable",
                        (await target.receive_json(timeout=2))["text"],
                    )
            self.assertEqual(self.events, [("en", "ml", 10240), ("ml", "en", 10240)])
