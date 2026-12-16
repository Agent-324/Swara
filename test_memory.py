import unittest

import numpy as np

from call_memory import CallMemory


class CorrectionTests(unittest.TestCase):
    def test_automatic_examples_require_two_turns_and_matching_sound(self):
        m = CallMemory()
        words = ["near", "plaza", "today"]
        vectors = np.eye(3)
        for phrase in [0, 0]:
            m.observe(phrase, words, vectors, "near PlazaX today")
        self.assertEqual(m.draft_matches(words), [])
        m.observe(1, words, vectors, "near PlazaX today")
        partial = ["near", "plaza", "to"]
        matches = m.draft_matches(partial)
        self.assertEqual(m.revise_draft(partial, vectors, matches)[0], "near plazax to")
        self.assertFalse(m.revise_draft(partial, vectors[[1,0,2]], matches)[1])
        self.assertFalse(m.draft_matches(["wrong", "plaza", "to"]))
        self.assertFalse(m.draft_matches(["near", "plaza", "to", "Delhi"]))
        self.assertFalse(m.draft_matches(["near", "plaza", "now"]))
        self.assertEqual(m.apply(2, "near plaza today", words, vectors)[0], "near plaza today")
        m.forget()
        self.assertFalse(m.draft_matches(words))

    def test_conflicting_review_resets_automatic_rule(self):
        m = CallMemory()
        for phrase, verified in enumerate(["on Monday", "on Monday", "on Sunday"]):
            m.observe(phrase, ["on", "someday"], np.eye(2), verified)
        self.assertFalse(m.draft_matches(["on", "someday", "morning"]))

    def test_spelling_and_sound_both_required(self):
        memory = CallMemory()
        a, b = np.eye(2)
        memory.apply(0, "Call Ajay", ["call", "ajay"], [a, b])
        self.assertTrue(memory.correct(0, 1, "Vijay"))
        self.assertEqual(memory.apply(1, "Ajay?", ["Ajay"], [b])[0], "Vijay?")
        self.assertEqual(memory.apply(2, "Ajay", ["Ajay"], [a])[0], "Ajay")
        self.assertEqual(memory.apply(3, "जय", ["जय"], [b])[0], "जय")
        self.assertEqual(CallMemory().apply(0, "Ajay", ["Ajay"], [b])[0], "Ajay")

    def test_unaligned_words_and_numbers_cannot_be_learned(self):
        memory = CallMemory()
        _, eligible, _ = memory.apply(0, "ഞാൻ meeting 123", ["जान", "meeting", "123"], np.eye(3))
        self.assertEqual(eligible, [1])
        for value in ("", "123", "two words", None):
            self.assertFalse(memory.correct(0, 1, value))
        for phrase in range(1, 7):
            memory.apply(phrase, "new", ["new"], np.eye(1))
        self.assertFalse(memory.correct(0, 1, "word"))


if __name__ == "__main__":
    unittest.main()
