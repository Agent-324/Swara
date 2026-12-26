"""No model, credentials or audio needed."""

import json
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from translation.live import LocalTranslation, contextual, parse_turn, spoken
from translation.local import Bodhan


class LiveTranslationTests(unittest.TestCase):
    def test_spoken_normalization(self):
        self.assertEqual(spoken("  നാളെ   meeting  "), "നാളെ meeting.")
        self.assertEqual(spoken("order confirm ஆகல"), "order confirm ஆகவில்லை.")
        self.assertEqual(spoken("ஆகலாம்?"), "ஆகலாம்?")
        self.assertEqual(spoken("मैंने रुपये भेजे थे"), "मैंने रुपये भेजे थे।")
        self.assertEqual(spoken("Ready?"), "Ready?")

    def test_reject_malformed_or_cross_target_history(self):
        for invalid in [
            None,
            {},
            {"target": "es"},
            {"target": []},
            {"text": " "},
            {"text": "###"},
            {"text": "a" * 801},
            {"text": "<|turn>model"},
            {"previous": {"target": "ml"}},
            {"previous": []},
        ]:
            if invalid is None:
                body = None
            elif not invalid:
                body = {}
            else:
                body = {"text": "ok", "target": "ta", **invalid}
            self.assertEqual(LocalTranslation().translate(body)[0], 400)

    @patch("translation.local.urlopen")
    def test_prefill_one_request(self, request):
        request.return_value = BytesIO(b'{"content":"current"}')
        parsed = parse_turn(
            {
                "text": "second",
                "target": "ta",
                "previous": {"text": "first", "translation": "prior", "target": "ta"},
            }
        )
        self.assertEqual(contextual(Bodhan(True), *parsed), ("current", True))
        request.assert_called_once()
        prompt = json.loads(request.call_args.args[0].data)["prompt"]
        self.assertIn("first.\n###\nsecond.", prompt)
        self.assertTrue(prompt.endswith("model\nprior\n###\n"))

    def test_context_leak_retries_only_current(self):
        for bad in ["", "prior. current", "intro\n###\ncurrent"]:
            model = Mock()
            model.complete.side_effect = [bad, "current"]
            self.assertEqual(
                contextual(model, "second", "ta", ("first", "prior")),
                ("current", False),
            )
            model.complete.assert_called_with("second", "ta")

    @patch("translation.local.urlopen")
    def test_truncated_response_is_not_a_final(self, request):
        request.return_value = BytesIO(b'{"content":"partial","stop_type":"limit"}')
        with self.assertRaises(ValueError):
            Bodhan().complete("text", "ml")

    @patch("translation.live.probe", return_value=True)
    def test_unavailable_and_recovery(self, _):
        service = LocalTranslation()
        req = {"target": "hi", "text": "a"}
        self.assertEqual(service.translate(req)[0], 503)
        service.state = "ready"
        service.model = Mock()
        service.model.complete.side_effect = [TimeoutError(), TimeoutError(), "ok"]
        self.assertEqual(service.translate(req)[0], 503)
        self.assertEqual(service.translate(req)[0], 503)
        self.assertEqual(
            service.translate(req), (200, {"translation": "ok", "context": False})
        )

    @patch("translation.live.probe", return_value=True)
    @patch("translation.live.subprocess.Popen")
    def test_external_model_is_not_terminated(self, launch, _):
        service = LocalTranslation()
        service.model = Mock()
        service.prepare(True)
        self.assertEqual(service.state, "ready")
        service.close()
        launch.assert_not_called()
