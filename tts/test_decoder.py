"""Exercise speaker isolation and checkpoint loading without gated weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


@unittest.skipUnless(torch, "requires torch and safetensors")
class DecoderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.first = torch.nn.Linear(6, 4)
        self.last = torch.nn.Linear(4, 2)
        decoder = SimpleNamespace(in_proj=self.first, out_proj=self.last)
        self.model = SimpleNamespace(
            net=SimpleNamespace(feat_dim=2, fm_decoder=decoder)
        )
        self.data = {
            "speaker": torch.full((4, 2), 0.01),
            "text": torch.full((4, 2), 0.02),
            "output": torch.full((2, 4), -0.02),
        }

    def write(self, step):
        save_file(
            self.data,
            self.folder / f"decoder-{step}.safetensors",
            metadata={"format": "swara-dh-1"},
        )

    def test_persistent_graph_pointers_and_language_switch(self):
        from tts.decoder import load

        self.write(128)
        self.write(24)
        original = self.first.weight.detach().clone()
        out = self.last.weight.detach().clone()
        address = self.first.weight.data_ptr()
        with patch("tts.decoder.FOLDER", self.folder):
            bank = load(self.model.net, strong=True)
        for mode in ("ml", "other", "other", "ml", "base"):
            bank.use(mode)
            self.assertEqual(self.first.weight.data_ptr(), address)
            delta = self.first.weight - original
            self.assertTrue((delta[:, :2] == 0).all())
            text = 0.35 if mode == "ml" else 0.0
            speaker = 1.0 if mode == "other" else text
            torch.testing.assert_close(delta[:, 2:4], self.data["text"] * text)
            torch.testing.assert_close(delta[:, 4:], self.data["speaker"] * speaker)
            torch.testing.assert_close(
                self.last.weight - out, self.data["output"] * text
            )

    def test_light_conditioning_only_changes_the_speaker_columns_outside_ml(self):
        from tts.decoder import configure

        self.write(24)
        original = self.first.weight.detach().clone()
        out = self.last.weight.detach().clone()
        with patch("tts.decoder.FOLDER", self.folder):
            self.assertTrue(configure(self.model))
        self.model.decoder_weights.use("ml")
        self.model.decoder_weights.use("other")
        self.assertTrue(torch.equal(self.first.weight[:, :4], original[:, :4]))
        torch.testing.assert_close(
            self.first.weight[:, 4:] - original[:, 4:], self.data["speaker"] * 0.35
        )
        self.assertTrue(torch.equal(self.last.weight, out))

    def test_malformed_checkpoint_cannot_partially_install(self):
        from tts.decoder import configure

        self.write(128)
        original = self.first.weight.detach().clone()
        with patch("tts.decoder.FOLDER", self.folder):
            self.assertFalse(configure(self.model, strong=True))
            for bad in (
                torch.zeros(2, 4),
                torch.full((4, 2), float("nan")),
                torch.ones(4, 2),
            ):
                self.data["speaker"] = bad
                self.write(24)
                self.assertFalse(configure(self.model))
                self.assertFalse(hasattr(self.model, "decoder_weights"))
                self.assertTrue(torch.equal(original, self.first.weight))

    def test_training_pairs_exclude_repeated_text_and_recordings(self):
        from tts.train_decoder import pairs

        samples = [
            ({"speaker": s, "sha": h, "seconds": 2.0}, t)
            for s, h, t in [
                ("a", "1", "x"),
                ("a", "1", "y"),
                ("a", "2", "x"),
                ("b", "3", "z"),
            ]
        ]
        selected = pairs(samples)
        self.assertTrue(selected)
        for (a, x), (b, y) in selected:
            self.assertEqual(a["speaker"], b["speaker"])
            self.assertNotEqual(a["sha"], b["sha"])
            self.assertNotEqual(x, y)

    def test_prompt_and_padding_contribute_no_loss(self):
        from tts.train_decoder import objective

        x = torch.zeros(1, 5, 2)
        prediction = torch.ones_like(x, requires_grad=True)
        valid = torch.tensor([[False, True, True, True, False]])
        loss = objective(prediction, x, x, 0.3, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue((prediction.grad[~valid] == 0).all())
        self.assertTrue((prediction.grad[valid] != 0).any())
