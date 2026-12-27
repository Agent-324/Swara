"""Small deterministic tests, independent of the gated model and speech corpus."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file

    from tts.fast_decoder import TextCondition
    from tts.pronunciation import configure, install
    from tts.sampler import VoiceSampler
except ImportError:
    torch = None


@unittest.skipUnless(torch, "requires the local voice environment")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "adapter.safetensors"
        net = SimpleNamespace(
            embed=torch.nn.Embedding(4, 2), pad_id=0, text_encoder=lambda x, **kwargs: x
        )
        self.model = SimpleNamespace(
            net=net,
            tok=SimpleNamespace(vocab_size=4, token2id={"a": 1, "ക": 2, "த": 3}),
        )
        self.cond = TextCondition(net, False)
        net.forward_text_inference_gt_duration = self.cond

    def test_only_malayalam_targets_change(self):
        original = self.model.net.embed.weight.detach().clone()
        save_file({"ids": torch.tensor([2]), "delta": torch.ones(1, 2)}, self.path)
        self.cond.malayalam = install(self.model, self.path, 0.5)
        for flag in (True, False, True):
            self.cond.separate = flag
            encoded, _ = self.cond(
                [[2, 1, 3]], torch.tensor([3]), [[2]], torch.tensor([1])
            )
            expected = original[[2, 2, 1, 3]]
            if flag:
                expected[1] += 0.5
            torch.testing.assert_close(encoded[0], expected)
        torch.testing.assert_close(self.model.net.embed.weight[:4], original)

    def test_rejects_unsafe_rows_before_modifying_weights(self):
        before = self.model.net.embed
        for ids, val in (
            ([1], 0.5),
            ([3], 0.5),
            ([2, 2], 0.5),
            ([2], float("nan")),
            ([2], 100.0),
        ):
            save_file(
                {"ids": torch.tensor(ids), "delta": torch.full((len(ids), 2), val)},
                self.path,
            )
            with self.assertRaises(ValueError):
                install(self.model, self.path)
            self.assertIs(before, self.model.net.embed)

    def test_broken_file_falls_back(self):
        with patch("tts.pronunciation.ADAPTER", self.path):
            self.assertFalse(configure(self.model))
            self.path.write_bytes(b"incomplete")
            self.assertFalse(configure(self.model))
            self.assertEqual(self.cond.malayalam, {})

    def test_cached_resampling_matches_float32_reference(self):
        import torchaudio

        from tts.live import resampler

        x = torch.sin(torch.arange(4093) * 0.18)
        expected = torchaudio.functional.resample(x, 16000, 24000)
        self.assertIs(resampler(), resampler())
        torch.testing.assert_close(resampler()(x), expected, atol=0.0, rtol=0.0)

    def test_guidance_only_changes_late_steps(self):
        calls = []

        def predict(speech_condition, text_condition, **kw):
            calls.append(float(speech_condition[0, 0, 0]))
            return text_condition + speech_condition

        net = SimpleNamespace(model_func=predict)
        solver = SimpleNamespace(sample=lambda *a, **kw: "fallback", model=net)
        module = SimpleNamespace(get_time_steps=lambda **kw: torch.linspace(0, 1, 9))
        with patch.dict(sys.modules, {"zipvoice.models.modules.solver": module}):
            sampler = VoiceSampler(solver, "cpu")
        x = torch.ones((1, 2, 1))
        args = (x * 0, x, x, torch.zeros((1, 2), dtype=torch.bool))
        actual = sampler(*args, 8, 1.0, 0.5)
        self.assertEqual(calls, [1.0] * 5 + [0.0] * 3)
        torch.testing.assert_close(actual, x * ((5 * 4 + 3 * 4.0) / 8))
        self.assertEqual(sampler(*args, 10, 1.0, 0.5), "fallback")
