import unittest
from concurrent.futures import Future
from unittest.mock import Mock

import numpy as np

from automatic_review import PauseReview, ReviewPool, accept, combine, route


class FusionTests(unittest.TestCase):
    def test_recover_latin_words_without_replacing_the_opening(self):
        for base, alternate, lang, expected in (
            (
                "இன்று பஸ் டிக்கெட் கிடைக்கும்",
                "இன்றைக்கு bus ticket கிடைக்கும்",
                "ta",
                "இன்று bus ticket கிடைக்கும்",
            ),
            ("ഇന്ന് കാർ പാർക്ക് ചെയ്യണം", "ഇപ്പോൾ car park ചെയ്യണം", "ml", "ഇന്ന് car park ചെയ്യണം"),
        ):
            with self.subTest(lang=lang):
                self.assertFalse(accept(base, alternate, lang))
                self.assertEqual(combine(base, alternate, lang), expected)

    def test_complementary_switches_from_both_hypotheses(self):
        self.assertEqual(
            combine("നാളെ Zoom മീറ്റിംഗ് കഴിഞ്ഞു", "നാളത്തെ സൂം meeting കഴിഞ്ഞു", "ml"),
            "നാളെ Zoom meeting കഴിഞ്ഞു",
        )
        self.assertEqual(
            combine("இன்று Zoom call முடிஞ்சது", "இன்று சூம் call முடிந்தது", "ta"),
            "இன்று Zoom call முடிந்தது",
        )

    def test_protect_repetitions_and_digits(self):
        base = "நாளை link link 6 மணிக்கு"
        self.assertEqual(combine(base, "நாளை link 6 மணிக்கே", "ta"), "நாளை link link 6 மணிக்கே")
        self.assertEqual(combine(base, "நாளை link 7 மணிக்கே", "ta"), base)

    def test_ignore_unrelated_or_unavailable_readings(self):
        base = "ഇന്ന് കാർ പാർക്ക് ചെയ്യണം"
        for alternate in (
            None,
            "",
            "இன்று car park செய்யணும்",
            "വീട്ടിൽ ഭക്ഷണം കഴിച്ചു",
            "ഇപ്പോൾ banana orange ചെയ്യണം",
            "ഇപ്പോൾ car தமிழ் ചെയ്യണം",
        ):
            with self.subTest(alternate=alternate):
                self.assertEqual(combine(base, alternate, "ml"), base)
        self.assertEqual(combine(base, "ഇപ്പോൾ car park ചെയ്യണം", "ta"), base)

    def test_whole_caption_still_eligible(self):
        alternate = "നാളെ meeting നടക്കും"
        self.assertEqual(combine("നാളെ meeting നടക്കുന്നു", alternate, "ml"), alternate)


class RoutingTests(unittest.TestCase):
    def test_pair_is_selected_from_evidence_not_a_previous_turn(self):
        self.assertEqual(route("auto", "இன்று meeting இருக்கு"), "ta")
        self.assertEqual(route("auto", "നാളെ meeting ഉണ്ട്"), "ml")
        self.assertIsNone(route("auto", "Just English"))
        self.assertIsNone(route("auto", "कल meeting है"))
        self.assertIsNone(route("auto", "ഇന്ന് meeting உண்டு"))
        self.assertIsNone(route("auto", "இன்று meeting", ("ml", "test")))
        self.assertEqual(route("ml", "hello"), "ml")
        self.assertIsNone(route("hi", "மாலை"))

    def test_english_repetition_numbers_and_language_are_preserved(self):
        base = "நாளை meeting meeting 4 மணிக்கு"
        self.assertTrue(accept(base, "நாளை meeting meeting 4 மணிக்கே", "ta"))
        self.assertFalse(accept(base, "நாளைக்கு meeting meeting 4 மணிக்கு", "ta"))
        self.assertFalse(accept("ഇന്ന് video call ഉണ്ട്", "ഇന്ന് call video ഉണ്ട്", "ml"))
        for bad in (
            "நாளை meeting 4 மணிக்கு",
            "நாளை meeting meeting 5 மணிக்கு",
            "നാളെ meeting meeting 4 മണിക്ക്",
            "meeting meeting 4",
            "நாளை meeting meeting 4 കല്യാണം",
        ):
            self.assertFalse(accept(base, bad, "ta"))
        self.assertFalse(accept("നാളെ meeting இருக்கு", "நாளை meeting இருக்கு", "ta"))

    def test_never_wait_and_invalidated_pauses(self):
        pool = Mock()
        pending, fresh = Future(), Future()
        pending.set_running_or_notify_cancel()
        pool.submit.side_effect = [pending, fresh]
        review = PauseReview(pool, "auto")
        for _ in range(5):
            review.feed(None, False, False, "", None)
        review.feed(None, True, False, "இன்று", None)
        self.assertIsNone(review.result())
        review.feed(None, False, False, "இன்று", None)
        pending.set_result("stale")
        self.assertIsNone(review.result())
        review.feed(None, True, False, "இன்று", None)
        fresh.set_result("fresh")
        self.assertEqual(review.result(), "fresh")

    def test_silence_submits_once_and_a_failed_review_is_optional(self):
        pool = Mock()
        failed = Future()
        failed.set_exception(ValueError("bad audio"))
        pool.submit.return_value = failed
        review = PauseReview(pool, "auto")
        for _ in range(5):
            review.feed(None, False, False, "ഇന്ന് meeting", None)
        for _ in range(3):
            review.feed(None, True, False, "ഇന്ന് meeting", None)
        review.feed(None, True, True, "ഇന്ന് meeting", None)
        pool.submit.assert_called_once()
        self.assertEqual(review.code, "ml")
        self.assertIsNone(review.result())

    def test_opening_ignores_case_and_punctuation(self):
        self.assertTrue(accept("Team, நாளை கூட்டம் இருக்கு", "team நாளை கூட்டம் இருக்கிறது", "ta"))
        self.assertFalse(accept("Team, நாளை கூட்டம் இருக்கு", "நாளை team கூட்டம் இருக்கு", "ta"))

    def test_busy_or_missing_pack(self):
        pool = ReviewPool(Mock(return_value="ok"), ["ta"])
        self.addCleanup(pool.executor.shutdown)
        self.assertIsNone(pool.submit("ml", []))
        pool.slot.acquire()
        self.assertIsNone(pool.submit("ta", []))
        pool.slot.release()
        self.assertEqual(pool.submit("ta", [np.zeros(1280)]).result(timeout=1), "ok")
