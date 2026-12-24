"""Safety checks for the early, cancelable specialist."""

from concurrent.futures import Future
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from automatic_review import PauseReview, ReviewPool
from shruti_review import recognize


def completed(text):
    job = Future()
    job.set_result(text)
    return job


class FastReviewTests(TestCase):
    def setUp(self):
        self.pool = Mock()
        self.pool.submit.return_value = completed("candidate")
        self.review = PauseReview(self.pool, "auto", anticipate=True)
        self.loud = np.full(1280, 0.1, dtype=np.float32)
        self.soft = self.loud.copy()
        self.soft[-240:] = 0
        for _ in range(5):
            self.review.feed(self.loud, False, False, "ഇന്ന്", None)

    def test_preview_requires_quiet_and_matching_route(self):
        self.review.feed(self.soft, False, False, "ഇന്ന്", None)
        self.assertEqual(len(self.pool.submit.call_args.args[1]), 6)
        self.assertIsNone(self.review.result())
        self.review.feed(self.soft, True, False, "ഇന്ന്", None)
        self.assertEqual(self.review.result(), "candidate")
        self.pool.submit.assert_called_once()

    def test_different_route_restarts(self):
        self.pool.submit.side_effect = [completed("old"), completed("new")]
        self.review.feed(self.soft, False, False, "ഇന്ന്", None)
        self.review.feed(self.soft, True, False, "தமிழ்", None)
        self.assertEqual(self.review.code, "ta")
        self.assertEqual(self.review.result(), "new")

    def test_resume_cancels_early_result(self):
        job = Future()
        job.stop_review = Event()
        self.pool.submit.return_value = job
        self.review.feed(self.soft, False, False, "ഇന്ന്", None)
        self.review.feed(self.loud, False, False, "ഇന്ന്", None)
        self.assertTrue(job.stop_review.is_set())
        self.assertIsNone(self.review.result())

    def test_busy_retry_uses_same_speech(self):
        self.pool.submit.side_effect = [None, completed("yes")]
        for _ in range(2):
            self.review.feed(self.soft, True, False, "ഇന്ന്", None)
        self.assertEqual(
            [len(c.args[1]) for c in self.pool.submit.call_args_list], [5, 5]
        )
        self.assertEqual(self.review.result(), "yes")

    def test_cancellation_stops_running_worker(self):
        entered = Event()

        def worker(audio, code, stop):
            entered.set()
            return stop.wait(2)

        pool = ReviewPool(worker, ["ml"], interruptible=True)
        self.addCleanup(pool.executor.shutdown)
        job = pool.submit("ml", [self.loud])
        self.assertTrue(entered.wait(1))
        self.assertIsNone(pool.submit("ml", [self.loud]))
        job.stop_review.set()
        self.assertTrue(job.result(timeout=1))

    @patch("shruti_review.available", return_value=["ml"])
    @patch("shruti_review.load")
    def test_cancel_before_next_token(self, load, _):
        class Model:
            def step(self, *args):
                raise AssertionError("called underlying model")

            def transcribe(self, *args, **kwargs):
                return self.step()

        load.return_value = Model()
        stop = Event()
        stop.set()
        self.assertIsNone(recognize(self.loud, "ml", stop))


class GuardTests(TestCase):
    def test_protect_english_in_malayalam_only(self):
        from shruti_primary import protects_drafts

        drafts = ["ഇന്ന് call", "ഇന്ന് call ഉണ്ട്"]
        self.assertFalse(protects_drafts(drafts[-1], "ഇന്ന് ഉണ്ട്", drafts, "ml"))
        self.assertTrue(protects_drafts(drafts[-1], "നാളെ call ഉണ്ട്", drafts, "ml"))
        self.assertTrue(protects_drafts("இன்று call", "இன்று", ["இன்று call"] * 2, "ta"))

    def test_single_draft_is_insufficient(self):
        from shruti_primary import protects_drafts

        self.assertTrue(protects_drafts("ഇന്ന് call", "ഇന്ന്", ["ഇന്ന്", "ഇന്ന് call"], "ml"))
