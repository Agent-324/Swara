"""Local tests for the Gama / SraVaani handoff without downloading weights."""
import unittest
from unittest.mock import Mock

from sravaani_live import OpeningDraft


class DraftTests(unittest.TestCase):
    def test_first_gama_output_retires_preview(self):
        engine = Mock(enabled=True)
        engine.step.return_value = (object(), "hi")
        draft = OpeningDraft(engine, "auto")
        self.assertEqual(draft.choose("", None, 1, False), ("hi", "sravaani"))
        self.assertEqual(draft.choose("hello", None, 2, False), ("hello", "gama"))
        self.assertEqual(draft.choose("", None, 3, False), ("", "gama"))
        self.assertIsNone(draft.state)
        engine.step.assert_called_once()

    def test_blank_final_never_promotes_a_draft(self):
        engine = Mock(enabled=True)
        engine.step.return_value = (object(), "meeting")
        draft = OpeningDraft(engine, "ml")
        draft.choose("", None, 1, False)
        self.assertEqual(draft.choose("", None, 2, True), ("", "gama"))
        self.assertIsNone(draft.state)

    def test_script_filter_and_caller_isolation(self):
        engine = Mock(enabled=True)
        engine.step.side_effect = [(1, "நாளை meeting"), (2, "நாளை meeting"),
                                   (3, "कल"), (4, "നാളെ meeting")]
        tamil = OpeningDraft(engine, "ta")
        malayalam = OpeningDraft(engine, "ml")
        self.assertEqual(tamil.choose("", None, 1, False)[0], "நாளை meeting")
        self.assertEqual(malayalam.choose("", None, 1, False)[0], "")
        self.assertEqual(tamil.choose("", None, 2, False)[0], "நாளை meeting")
        self.assertEqual(malayalam.choose("", None, 2, False)[0], "നാളെ meeting")
        self.assertEqual([call.args[0] for call in engine.step.call_args_list], [None, None, 1, 2])

    def test_work_is_bounded_and_failure_does_not_break_finals(self):
        engine = Mock(enabled=True)
        engine.step.return_value = (object(), "hello")
        draft = OpeningDraft(engine, "en")
        for frame in range(1, 100):
            draft.choose("", None, frame, False)
        self.assertEqual(engine.step.call_count, 15)
        self.assertIsNone(draft.state)
        engine.step.side_effect = RuntimeError("unavailable")
        draft = OpeningDraft(engine, "en")
        self.assertEqual(draft.choose("", None, 1, False), ("", "gama"))
        self.assertFalse(engine.enabled)
        self.assertEqual(draft.choose("hi", None, 2, True), ("hi", "gama"))
