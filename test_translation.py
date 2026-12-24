import csv
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from translation.local import TAGS, Bodhan, translate


class TranslationTests(unittest.TestCase):
    def test_context_returns_current_only(self):
        model = Mock()
        for output in ("पहले।\n\nअब।", "पहले। अब।"):
            model.translate.return_value = output
            self.assertEqual(translate(model, "Now.", "en", "hi", "Before."), "अब।")
            model.translate.assert_called_with("Before.\n\nNow.", "en", "hi")

    def test_missing_boundary_retries_without_previous(self):
        model = Mock()
        model.translate.side_effect = ["Unclear", "Current"]
        self.assertEqual(translate(model, "ഇപ്പോൾ", "ml", "en", "മുമ്പ്"), "Current")
        model.translate.assert_called_with("ഇപ്പോൾ", "ml", "en")

    @patch("translation.local.urlopen")
    def test_indian_pair_direct_and_pivot(self, request):
        import json
        from io import BytesIO

        request.side_effect = [
            BytesIO(b'{"content":"direct"}'),
            BytesIO(b'{"content":"intermediate"}'),
            BytesIO(b'{"content":"pivot"}'),
        ]
        self.assertEqual(Bodhan(direct=True).translate("test", "ta", "ml"), "direct")
        self.assertEqual(request.call_count, 1)
        self.assertEqual(Bodhan().translate("test", "ta", "ml"), "pivot")
        self.assertEqual(request.call_count, 3)
        self.assertIn(
            "intermediate", json.loads(request.call_args.args[0].data)["prompt"]
        )

    def test_passthrough_and_unknown(self):
        model = Mock()
        self.assertEqual(translate(model, "   ", "ta", "en"), "   ")
        self.assertEqual(translate(model, "hello", "en", "en"), "hello")
        with self.assertRaises(ValueError):
            translate(model, "hello", "en", "auto")
        model.translate.assert_not_called()

    def test_balanced_coverage(self):
        with (Path(__file__).parent / "translation/calls.tsv").open(
            encoding="utf-8-sig"
        ) as f:
            data = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(data), 30)
        self.assertEqual(
            {(r["source"], r["target"]) for r in data[:24]},
            {(s, t) for s in TAGS for t in TAGS if s != t},
        )
        for a, b in zip(data[24::2], data[25::2]):
            self.assertEqual(a["current"], b["current"])
            self.assertNotEqual(a["previous"], b["previous"])
            self.assertNotEqual(a["reference"], b["reference"])
