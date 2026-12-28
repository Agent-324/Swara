"""Run with the demo dependencies and demo directory on PYTHONPATH."""

import asyncio
import json
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bridge import Participant, WSMsgType


class CallPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_caption_queue_does_not_discard_turns(self):
        caller = Participant(AsyncMock(), "en", True)
        caller.peer = Participant(AsyncMock(), "ml", True)

        async def stream():
            for n in range(1, 7):
                data = {"text": str(n), "onset": n, "last": n, "final": True}
                yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(data))

        task = asyncio.create_task(caller.captions(stream()))
        await asyncio.sleep(0)
        self.assertTrue(caller.turns.full())
        results = [await asyncio.wait_for(caller.turns.get(), 1) for _ in range(6)]
        await task
        self.assertEqual([turn[0] for turn in results], list("123456"))

    async def test_audio_is_tagged_with_its_source_turn(self):
        caller = Participant(AsyncMock(), "en", True)
        caller.peer = Participant(AsyncMock(), "ml", True)
        await caller.speech.put((321, {"text": "hello"}, bytes(3200 * 4)))
        done = asyncio.Event()
        caller.peer.ws.send_bytes.side_effect = lambda data: done.set()
        with patch("bridge.post", new=AsyncMock(return_value=b"wav")):
            task = asyncio.create_task(caller.synthesize(None, asyncio.Lock()))
            try:
                await asyncio.wait_for(done.wait(), 1)
                caller.peer.ws.send_bytes.assert_awaited_once_with(
                    struct.pack("<BI", 1, 321) + b"wav"
                )
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
