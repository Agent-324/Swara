import unittest
from unittest.mock import patch
import numpy as np

import shruti_review as review


class ReviewTests(unittest.TestCase):
    @patch("shruti_review.available", return_value=["ta"])
    @patch("shruti_review.load")
    def test_only_installed_languages_and_speech(self, model, _):
        self.assertIsNone(review.recognize(np.ones(100), "auto"))
        self.assertEqual(review.recognize(np.zeros(100), "ta"), "")
        model.assert_not_called()
        model.return_value.transcribe.return_value = {"text": " நான் ready "}
        self.assertEqual(review.recognize(np.ones(16000, dtype="f") * .001, "ta"), "நான் ready")
        self.assertLessEqual(model.return_value.transcribe.call_args.args[0].max(), .13)

    @patch("shruti_review.available", return_value=["hi"])
    @patch("shruti_review.load", side_effect=OSError)
    def test_busy_or_bad_model_does_not_block_live_audio(self, model, _):
        with review.LOCK:
            self.assertIsNone(review.recognize(np.ones(100), "hi"))
        model.assert_not_called()
        self.assertIsNone(review.recognize(np.ones(100), "hi"))
        self.assertFalse(review.LOCK.locked())
