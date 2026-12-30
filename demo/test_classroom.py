"""Exercise the real review client against an isolated local two-seat room."""

import asyncio
import secrets
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from classroom import Classroom

from colab.review import connect, review_once


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = Classroom.__new__(Classroom)
        self.engine.key = secrets.token_urlsafe(32)
        self.engine.latest = self.engine.expiry = None
        self.engine.detector = None
        self.a = self.engine.caller(
            Mock(closed=False, send_json=AsyncMock()), "ml", True
        )
        self.b = self.engine.caller(
            Mock(closed=False, send_json=AsyncMock()), "en", True
        )
        self.a.peer, self.b.peer = self.b, self.a
        app = web.Application(client_max_size=4096)
        app.router.add_post("/review", self.engine.review)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.addCleanup(self.engine.clear)
        self.url = str(self.client.make_url("/")).rstrip("/")
        self.line = {
            "type": "line",
            "last": 1,
            "text": "ഹലോ",
            "translation": "Hi",
            "target": "en",
        }
        self.audio = np.full(16000, 0.125, dtype="<f4")

    async def post(self, data, key=None):
        return await self.client.post(
            "/review",
            headers={"Authorization": "Bearer " + (key or self.engine.key)},
            json=data,
        )

    async def test_both_opt_in_and_valid_host_required(self):
        for a, b in [(False, True), (True, False), (False, False)]:
            self.a.review, self.b.review = a, b
            self.engine.offer(self.a, self.line, self.audio)
            self.assertIsNone(self.engine.latest)
            self.assertEqual((await self.post({"action": "read"})).status, 409)
        self.assertEqual((await self.post({"action": "read"}, "wrong")).status, 403)
        with (
            patch(
                "colab.review.getpass", return_value="https://a.trycloudflare.com/#seat"
            ),
            self.assertRaises(ValueError),
        ):
            connect()

    async def test_notebook_reads_and_publishes_once(self):
        self.engine.offer(self.a, self.line, self.audio)
        model = Mock()
        model.caption.return_value = {
            "text": "ഹലോ",
            "translation": "Hello",
            "target": "en",
        }
        await asyncio.to_thread(review_once, model, (self.url, self.engine.key))
        pcm, src, dst = model.caption.call_args.args
        np.testing.assert_allclose(pcm, self.audio, atol=1 / 32768)
        self.assertEqual((src, dst), ("ml", "en"))
        for who in (self.a, self.b):
            who.ws.send_json.assert_awaited_once()
            msg = who.ws.send_json.await_args.args[0]
            self.assertEqual(
                (msg["type"], msg["translation"], msg.get("mine", False)),
                ("review", "Hello", who == self.a),
            )
        self.assertEqual((await self.post({"action": "read"})).status, 409)

    async def test_backup_retranslates_without_sending_audio(self):
        self.a.tap = True
        self.engine.offer(self.a, self.line, self.audio)
        self.assertIsNone(self.engine.latest[-1])
        response = await (await self.post({"action": "read"})).json()
        self.assertEqual(response["audio"], "")
        model = Mock()
        model.mt.translate.return_value = (200, {"translation": "Hi again"})
        await asyncio.to_thread(review_once, model, (self.url, self.engine.key))
        model.caption.assert_not_called()
        model.mt.translate.assert_called_once()
        for who in (self.a, self.b):
            self.assertEqual(
                who.ws.send_json.await_args.args[0]["translation"], "Hi again"
            )

    async def test_stale_response_rejected(self):
        self.engine.offer(self.a, self.line, self.audio)
        body = await (await self.post({"action": "read"})).json()
        response = {
            "id": body["id"],
            "action": "publish",
            "text": "hi",
            "translation": "hey",
        }
        self.engine.offer(self.a, self.line, self.audio)
        self.assertEqual((await self.post(response)).status, 409)
        self.engine.clear()
        self.assertEqual((await self.post(response)).status, 409)
        self.b.ws.send_json.assert_not_awaited()
