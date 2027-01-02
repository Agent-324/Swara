"""Deterministic, offline tests of streaming behavior and the production delivery loop."""

import asyncio
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import interpret
import modal_call
import numpy as np

from speech_gate import Gate


def packet(n):
    return struct.pack("<h", n) * interpret.FRAME


class Decisions(unittest.TestCase):
    def test_conservative(self):
        for lang, left, right in [
            ("en", "the meeting starts at", "seven"),
            ("en", "she paid two hundred", "rupees"),
            ("en", "we will catch the bus", "not the train"),
            ("en", "when I reached the station", "the train was gone"),
            ("ml", "ഞങ്ങൾ വീട്ടിൽ എത്തിയപ്പോൾ", "അവർ പോയിരുന്നു"),
            ("ml", "അവൻ പറഞ്ഞു എന്ന്", "ഞാൻ കരുതി"),
            ("ml", "ഞങ്ങൾ നേരത്തെ എത്തി", "ഇല്ല"),
        ]:
            self.assertFalse(
                interpret.stable_prefix(left, left + " " + right, lang, 220)
            )
        self.assertFalse(
            interpret.stable_prefix(
                "we went home today", "we went home yesterday then", "en", 220
            )
        )
        self.assertFalse(
            interpret.stable_prefix(
                "we went home today", "we went home today", "en", 220
            )
        )

    def test_evidence(self):
        engine = Mock()
        for lang, left, right in [
            ("en", "We went home today.", "Then"),
            ("ml", "ഞങ്ങൾ വീട്ടിൽ പോയി.", "പിന്നെ"),
        ]:
            engine.transcribe.side_effect = [left + " " + right, left]
            self.assertEqual(
                interpret.choose(engine, np.zeros(40 * 1280), lang, [(30, 190)]),
                (30, left),
            )
        engine.transcribe.side_effect = ["you cannot go home now", "you can go home"]
        self.assertEqual(
            interpret.choose(engine, np.zeros(40 * 1280), "en", [(30, 180)])[0], 0
        )

    def test_stable_malayalam_boundary_after_legacy_chillu(self):
        left = "ഞങ്ങൾ ജോലി പൂർത്തിയാക്കി"
        expanded = "ഞങ്ങള്\u200d ജോലി പൂർത്തിയാക്കി പിന്നെ വീട്ടിൽ പോയി"
        self.assertTrue(interpret.stable_prefix(left, expanded, "ml", 120))
        self.assertFalse(interpret.stable_prefix(left, expanded, "ml", 70))
        self.assertFalse(
            interpret.stable_prefix(left, expanded.replace("ജോലി", "പഠനം"), "ml", 120)
        )
        self.assertFalse(interpret.stable_prefix(left, left + " എന്ന് പറഞ്ഞു", "ml", 240))
        self.assertFalse(interpret.stable_prefix(left, left + " ഇല്ല", "ml", 200))

    def test_queue_accounting_at_normal_speed(self):
        for duration in (30, 60, 90):
            rows = [{"received": i + 2, "duration": 1.5} for i in range(duration)]
            timing = interpret.playback_breakdown(rows, duration)
            self.assertEqual(timing["extra"], duration * 0.5)
            self.assertEqual(timing["tail"], 2 + duration * 0.5)
            self.assertEqual(timing["idle"], 0)
            self.assertEqual(timing["peak_queue"], (duration - 1) * 0.5)
        rows = [{"received": 5, "duration": 3}, {"received": 26, "duration": 21}]
        timing = interpret.playback_breakdown(rows, 24)
        self.assertEqual(timing["extra"], 0)
        self.assertEqual(timing["longest_idle"], 18)
        self.assertEqual(timing["tail"], 23)

    def test_gate_long(self):
        for seconds in [30, 60, 90]:
            gate = Gate(None, whole_turn=True)
            gate.continuous = True
            gate.probability = Mock()
            ends = []
            for i in range(1, int(seconds / 0.08) + 7):
                gate.probability.return_value = float(i <= int(seconds / 0.08))
                for last, _, final in gate.feed(i, np.full(1280, 0.1)):
                    if final:
                        ends.append((gate.onset, last))
            self.assertEqual(ends, [(1, int(seconds / 0.08) + 6)])


class Delivery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.caller = modal_call.Caller(AsyncMock(), "en", True)
        self.peer = modal_call.Caller(AsyncMock(), "ml", True)
        self.caller.peer = self.peer
        self.peer.flac = True
        self.worker = Mock()
        self.caller.backend = SimpleNamespace(worker=self.worker, touch=Mock())
        self.span = interpret.Span(10, 3)
        self.lock = asyncio.Lock()
        self.task = None
        self.line = {
            "text": "we can go home",
            "translation": "വീട്ടിൽ പോകാം",
            "target": "ml",
        }

    async def asyncTearDown(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    async def test_concurrent_input(self):
        refs = []
        previous = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def review(data, source, target, cuts, final, prior):
            previous.append(prior)
            return (len(data) // 2560 if final else cuts[0][0]), self.line

        async def say(data, line):
            refs.append(data)
            entered.set()
            await release.wait()
            return b"fLaCok"

        self.worker.review.remote.aio = review
        self.worker.say.remote.aio = say
        frames = [packet(0 if i in (30, 31) else 800 + i) for i in range(85)]
        with patch.object(
            modal_call.voice_codec, "compress", side_effect=lambda b, _: b
        ):
            for data in frames[:42]:
                self.span.append(data, False)
            self.task = asyncio.create_task(
                self.caller.interpret_span(self.lock, self.span)
            )
            await asyncio.wait_for(entered.wait(), 2)
            self.assertEqual(self.span.sent, 31)
            for i, data in enumerate(frames[42:], 43):
                self.span.append(data, i == len(frames))
            release.set()
            await asyncio.wait_for(self.task, 2)
        self.assertEqual(previous, [None, self.line])
        self.assertEqual(b"".join(refs), b"".join(frames))
        lines = [a.args[0] for a in self.peer.ws.send_json.await_args_list]
        self.assertEqual(
            [(m["onset"], m["last"], m["section"], m["pauseMs"]) for m in lines],
            [(10, 40, 1, 240), (41, 94, 2, 0)],
        )
        self.assertEqual(
            [
                struct.unpack_from("<I", a.args[0], 1)[0]
                for a in self.peer.ws.send_bytes.await_args_list
            ],
            [40, 94],
        )

    async def test_unstable_draft_failure_fallback(self):
        self.worker.review.remote.aio = AsyncMock(
            side_effect=[(0, {"draft": "unstable"}), RuntimeError()]
        )

        async def stream(data, *_):
            self.assertEqual(len(data), 43 * 2560)
            yield self.line
            yield b"RIFFtest"

        self.caller.backend.stream = stream
        for i in range(42):
            self.span.append(packet(0 if i in (30, 31) else 1000), False)
        self.task = asyncio.create_task(
            self.caller.interpret_span(self.lock, self.span)
        )
        await asyncio.sleep(0.04)
        self.assertEqual(self.span.sent, 0)
        self.peer.ws.send_bytes.assert_not_awaited()
        self.assertFalse(self.lock.locked())
        self.span.append(packet(0), True)
        await asyncio.wait_for(self.task, 2)
        self.assertEqual(self.peer.ws.send_bytes.await_count, 1)
        self.assertEqual(self.span.sent, 43)

    async def test_synthesis_failure_does_not_repeat(self):
        self.worker.review.remote.aio = AsyncMock(return_value=(8, self.line))
        self.worker.say.remote.aio = AsyncMock(side_effect=RuntimeError())
        for i in range(8):
            self.span.append(packet(300), i == 7)
        await self.caller.interpret_span(self.lock, self.span)
        self.assertEqual(
            [a.args[0]["type"] for a in self.peer.ws.send_json.await_args_list],
            ["line", "notice"],
        )
        self.assertEqual(self.span.sent, 8)
        self.peer.ws.send_bytes.assert_not_awaited()

    async def test_limits_and_remaining_audio(self):
        for duration in (30, 60, 90):
            span = interpret.Span(1)
            count = round(duration / 0.08) + 5
            data = [packet(i + 2000) for i in range(count)]
            for i, p in enumerate(data):
                span.append(p, i == count - 1)
            sent = []
            while (window := await span.next_window()) is not None:
                buf, _, final = window
                self.assertTrue(final)
                self.assertLessEqual(len(buf), 960000)
                sent.append(buf)
                span.commit(len(buf) // 2560, self.line)
            self.assertEqual(b"".join(sent), b"".join(data))

    async def test_held_clause_wakes_on_deadline_or_skip_without_more_input(self):
        for interrupt in (False, True):
            span = interpret.Span(1)
            for i in range(42):
                span.append(packet(0 if i in (30, 31) else 1000), False)
            span.queued(12 if interrupt else 1.85)
            pending = asyncio.create_task(span.next_window())
            await asyncio.sleep(0)
            self.assertFalse(pending.done())
            if interrupt:
                span.skip_playback()
            _, cuts, final = await asyncio.wait_for(pending, 1)
            self.assertFalse(final)
            self.assertEqual(cuts, [(31, 160)])

    async def test_recheck_once(self):
        for i in range(42):
            self.span.append(packet(0 if i in (30, 31) else 1000), False)
        self.assertEqual((await self.span.next_window())[1], [(31, 160)])
        for _ in range(13):
            self.span.append(packet(1000), False)
        self.assertEqual((await self.span.next_window())[1], [(31, 160)])
        for _ in range(14):
            self.span.append(packet(1000), False)
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.span.next_window(), 0.02)

    async def test_owner_must_select_supported_pair(self):
        from host import Room

        for owner, guest, language, expected in [
            (True, False, "ml", True),
            (False, True, "ml", False),
            (True, True, "hi", False),
        ]:
            room = Room(None)
            room.cloud = self.caller.backend
            room.people = {1: self.peer, 0: self.caller}
            self.caller.pilot = owner
            self.peer.pilot = guest
            self.peer.lang = language
            for peer in room.people.values():
                peer.ws.closed = False
                peer.peer = None
                peer.ready = True
            await room.pair(self.caller)
            self.assertEqual(self.caller.simul, expected)
            self.assertEqual(self.peer.simul, expected)

    async def test_incremental_30_60_90_second_calls(self):
        for seconds in (30, 60, 90):
            for lang in ("en", "ml"):
                span = interpret.Span(1)
                self.caller.lang = lang
                self.peer.lang = "ml" if lang == "en" else "en"
                output = []

                async def review(
                    data, source, target, cuts, final, prior, received=output
                ):
                    self.assertNotEqual(source, target)
                    self.assertEqual(prior, self.line if received else None)
                    return (len(data) // 2560 if final else cuts[0][0]), self.line

                async def say(data, line, received=output):
                    received.append(data)
                    return b"fLaCok"

                self.worker.review.remote.aio = review
                self.worker.say.remote.aio = say
                packets = int(seconds / 0.08)
                frames = [
                    packet(0 if i % 40 in (30, 31) else 500 + i) for i in range(packets)
                ]
                with patch.object(
                    modal_call.voice_codec, "compress", side_effect=lambda b, _: b
                ):
                    self.task = asyncio.create_task(
                        self.caller.interpret_span(self.lock, span)
                    )
                    for i, frame in enumerate(frames):
                        span.append(frame, i == packets - 1)
                        if i % 5 == 0:
                            await asyncio.sleep(0)
                        if i == 60:
                            self.assertTrue(output)
                    await asyncio.wait_for(self.task, 3)
                self.assertEqual(b"".join(output), b"".join(frames))
                self.assertEqual(span.sent, packets)

    async def test_playback_headroom_can_extend_reference_but_never_holds_last_words(
        self,
    ):
        for i in range(42):
            self.span.append(packet(0 if i in (30, 31) else 1000), False)
        self.span.queued(6)
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.span.next_window(), 0.02)
        for i in range(42, 72):
            self.span.append(packet(0 if i in (60, 61) else 1000), False)
        buf, cuts, final = await self.span.next_window()
        self.assertEqual(cuts, [(61, 160)])
        self.span.commit(61, self.line)
        self.span.append(packet(0), True)
        buf, cuts, final = await self.span.next_window()
        self.assertTrue(final)
        self.assertEqual(len(buf), 12 * 2560)
