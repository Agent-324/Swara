import asyncio
import hashlib
import unittest
from unittest.mock import AsyncMock, Mock, patch

import mobile
import modal_call
from aiohttp.test_utils import TestClient, TestServer


class MobileTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 1
        self.warm = AsyncMock()
        self.balance = AsyncMock(return_value=24)
        with patch.object(modal_call, "load_detector", return_value=Mock()):
            backend = modal_call.Backend(None)
        self.service = mobile.Service(
            hashlib.sha256(b"test-owner").hexdigest(),
            backend,
            self.balance,
            self.warm,
            clock=lambda: self.now,
        )
        self.client = TestClient(TestServer(self.service.application()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def control(self, action, key="test-owner"):
        return await self.client.post(
            "/control/" + action, headers={"Authorization": "Bearer " + key}
        )

    async def test_protected(self):
        self.assertEqual((await self.control("start", "wrong")).status, 403)
        self.balance.assert_not_called()
        self.balance.side_effect = ValueError()
        self.assertEqual((await self.control("start")).status, 503)
        self.warm.assert_not_called()
        self.assertEqual(self.service.state()["state"], "off")

    async def test_start_stop(self):
        await asyncio.gather(self.control("start"), self.control("start"))
        state = await (await self.control("status")).json()
        self.warm.assert_awaited_once()
        self.assertEqual(state["state"], "ready")
        self.assertNotEqual(state["owner"], state["guest"])
        self.assertEqual((await self.control("stop", state["guest"])).status, 403)
        ws = await self.client.ws_connect("/call", origin="https://demo.modal.run")
        await ws.send_json(
            {
                "lang": "en",
                "cloud": "Modal",
                "consent": True,
                "voice": True,
                "token": state["owner"],
            }
        )
        self.assertEqual((await ws.receive_json())["type"], "ready")
        stop = asyncio.create_task(self.control("stop"))
        await ws.receive(timeout=3)
        self.assertEqual((await stop).status, 200)
        await self.control("start")
        self.assertNotEqual(
            (await (await self.control("status")).json())["guest"], state["guest"]
        )
        self.now += 181
        await self.service.expire()
        self.assertIsNone(self.service.room)

    async def test_cancel_and_limit(self):
        self.warm.side_effect = asyncio.Event().wait
        await self.control("start")
        self.assertEqual(self.service.state()["state"], "starting")
        await self.control("stop")
        self.assertTrue(self.service.task.cancelled())
        await self.control("start")
        self.now += 1801
        await self.service.expire()
        self.assertIsNone(self.service.room)
