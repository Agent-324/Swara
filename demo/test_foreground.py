"""Regression checks for the notebook host and authenticated phone invitation."""

import unittest
from unittest.mock import AsyncMock, Mock, patch

import foreground
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bridge import Participant


class ForegroundTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch.object(foreground, "load_detector", return_value=Mock()):
            self.room = foreground.Conversation(None, "https://test.trycloudflare.com")
        app = web.Application()
        app.router.add_get("/call", self.room.call)
        app.router.add_get("/notebook", self.room.call)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_guest_qr_has_only_guest_capability(self):
        req = Mock(host="127.0.0.1:8779", method="GET", path="/")
        page = (await self.room.dashboard(req)).text
        self.assertIn(
            'data-link="' + self.room.url + "/#" + self.room.tokens[1] + '"', page
        )
        self.assertNotIn(self.room.tokens[0], page)
        self.assertNotIn("?role=guest", page)

    async def test_missing_voice_permission_and_wrong_seat(self):
        for path, token, voice in [
            ("/call", self.room.tokens[1], False),
            ("/notebook", self.room.tokens[1], True),
        ]:
            ws = await self.client.ws_connect(path, origin=self.room.url)
            await ws.send_json(
                {
                    "lang": "ml",
                    "token": token,
                    "notebook": True,
                    "consent": True,
                    "voice": voice,
                }
            )
            self.assertEqual((await ws.receive()).data, 4001)
            await ws.close()

    async def test_route_audio_to_listener(self):
        host = Participant(AsyncMock(), "en", True)
        guest = Participant(AsyncMock(), "ml", True)
        host.peer, guest.peer = guest, host
        host.waiting = {}
        self.room.people = {0: host, 1: guest}
        for i in range(1, 5):
            guest.frames.append((i, bytes(2560)))
        await self.room.submit(guest, 1, 4)
        event = host.ws.send_json.await_args.args[0]
        self.assertEqual((event["source"], event["target"]), ("ml", "en"))
        await self.room.result(
            host,
            {"uid": event["uid"], "text": "ഹായ്", "translation": "Hi", "wav": "UklGRg=="},
        )
        self.assertFalse(host.waiting)
        host.ws.send_bytes.assert_awaited_once()
        guest.ws.send_bytes.assert_not_awaited()
        self.assertTrue(guest.ws.send_json.await_args.args[0]["mine"])
