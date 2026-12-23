"""Offline tests for the timing and code-mixing benchmark."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from compare_streams import metrics, packets
from sravaani_live import align_encoder_devices


class PanelTests(unittest.TestCase):
    def test_cpu_does_not_require_scripted_encoder(self):
        model = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        align_encoder_devices(model, None)

    def test_scripted_mask_follows_cuda_without_changing_weights(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is optional for Gama")

        class Mask(torch.nn.Module):
            def forward(self, x):
                return torch.arange(x.size(0), device="cpu")

        enc = torch.jit.trace(Mask(), torch.ones(2))
        model = SimpleNamespace(device=torch.device("cuda:0"), encoder_first=None,
                                encoder=enc, _ensure_loaded=lambda: None)
        align_encoder_devices(model, torch)
        devices = [n.output().toIValue() for n in enc.graph.findAllNodes("prim::Constant")
                   if str(n.output().type()) == "Device"]
        self.assertEqual(devices, [model.device])

    @patch("compare_streams.sleep")
    def test_padding_at_and_between_packet_boundaries(self, _):
        for size in (1280, 1281):
            x = np.ones(size, dtype="f")
            sent = list(packets(x, 0))
            self.assertEqual(sum(q for _, q, _ in sent), 4)
            self.assertEqual(sum(f for _, _, f in sent), 1)
            self.assertTrue(sent[-1][2])
            signal = np.concatenate([a for a, _, _ in sent])
            np.testing.assert_array_equal(signal[:size], x)
            self.assertFalse(signal[size:].any())

    def test_first_word_revision_and_script_metrics(self):
        events = [(0.15, "நா"), (0.35, "நான்"), (0.4, "we"), (0.7, "நான்"), (1.3, "நான் ready")]
        r = metrics(events, "நான் ready ready", 1)
        self.assertEqual((r["first_ms"], r["stable_ms"], r["tail_ms"]), (150,700,300))
        self.assertEqual((r["latin_hits"], r["latin_total"]), (1,2))
        self.assertTrue(r["both_scripts"])

    def test_wrong_script_or_empty(self):
        for text in ("", "meeting", "मीटिंग meeting", "മീറ്റിംഗ്"):
            r = metrics([(1.4,text)], "ഇന്ന് meeting", 1)
            self.assertFalse(r["both_scripts"])
            if not text:
                self.assertIsNone(r["first_ms"])
                self.assertIsNone(r["stable_ms"])
