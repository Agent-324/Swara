"""No models, network or human recordings required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from demo import voice_inputs, voice_trial
from demo.spoken_ml import alternative
from demo.voice_results import shortlist


class SpokenTest(unittest.TestCase):
    def test_whole_words_and_fallback(self):
        turn = {
            "source": "en",
            "target": "ml",
            "text": "We need the first bus tomorrow",
            "translation": "നാളെ ഞങ്ങൾക്ക് ആദ്യത്തെ ബസ് വേണം.",
        }
        self.assertEqual(alternative(turn), "നാളെ ഞങ്ങൾക്ക് ആദ്യ ബസ് വേണം.")
        for change in [
            {"source": "ta"},
            {"target": "hi"},
            {"text": "We need a bus"},
            {"text": "We don't need the first bus"},
            {"text": "The first bus?"},
            {"text": "Um, the first bus"},
            {"translation": "നാളെ ആദ്യത്തെ ബസ് വേണ്ട."},
            {"translation": "ആദ്യത്തെ ബസ് 8 മണിക്ക് എത്തും."},
            {"translation": "അത് ആദ്യത്തെ ബസ് ആണ് VRAM."},
            {"translation": "നാളെ ഞങ്ങൾക്ക് ആദ്യത്തെ ബസ്സിൽ പോകണം."},
            {"translation": "നാളെ ഞങ്ങൾക്ക് ആദ്യത്തെ വേണം."},
        ]:
            modified = turn | change
            self.assertEqual(alternative(modified), modified["translation"])

    def test_changed_text_requires_review(self):
        a = {
            "id": "a",
            "lang": "ml",
            "arm": "baseline",
            "seconds": 5,
            "edits": 2,
            "identity": 0.8,
            "pitch": 0.7,
            "energy": 0.6,
        }
        b = dict(a, arm="tuned", seconds=4, edits=0, different_text=True)
        self.assertEqual(shortlist([a, b]), [])


class SpeakerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "voice-inputs"
        self.inputs.mkdir()
        self.case = {
            "id": "clip-a",
            "consent": True,
            "english": "We need the first bus tomorrow.",
            "malayalam": "നാളെ ഞങ്ങൾക്ക് ആദ്യത്തെ ബസ് വേണം.",
        }
        self.wave = self.inputs / "clip-a.wav"
        sf.write(self.wave, 0.1 * np.sin(0.08 * np.arange(64000)), 16000)

    def plan(self, *cases):
        (self.inputs / "clips.json").write_text(json.dumps(cases), encoding="utf8")

    def test_no_invalid_references(self):
        for change in [
            {"consent": False},
            {"consent": "yes"},
            {"id": "../clip-a"},
            {"malayalam": " "},
            {"spoken": "നാളെ 7"},
            {"id": "clip-missing"},
        ]:
            self.plan(self.case | change)
            with self.assertRaises(ValueError):
                voice_inputs.recordings(self.inputs)
        self.plan(self.case, self.case)
        with self.assertRaises(ValueError):
            voice_inputs.recordings(self.inputs)
        self.plan(self.case)
        for audio in [np.zeros(64000), np.ones(20000), np.ones((64000, 2))]:
            sf.write(self.wave, audio, 16000)
            with self.assertRaises(ValueError):
                voice_inputs.recordings(self.inputs)

    def test_local_only(self):
        self.plan(self.case)
        with (
            patch.object(voice_trial, "ROOT", self.root),
            patch.object(voice_trial, "OUT", self.root / "out"),
        ):
            with self.assertRaises(ValueError):
                voice_trial.prepare("speakers", cloud=True)
            row = voice_trial.prepare("speakers")[0]
            self.assertNotIn("translations", row)
            self.assertNotIn("consent", row)
            with self.assertRaises(FileExistsError):
                voice_trial.prepare("speakers")
        self.plan(dict(self.case, spoken="നാളെ ഞങ്ങൾക്ക് ആദ്യ ബസ് വേണം."))
        with (
            patch.object(voice_trial, "ROOT", self.root),
            patch.object(voice_trial, "OUT", self.root / "second"),
        ):
            row = voice_trial.prepare("speakers")[0]
            self.assertEqual(row["translations"]["tuned"], "നാളെ ഞങ്ങൾക്ക് ആദ്യ ബസ് വേണം.")
