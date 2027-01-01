"""Exercise repeated full-precision switches offline without a GPU."""

import unittest
from types import SimpleNamespace

import torch
from shared_weights import SharedWeights


class SharingTest(unittest.TestCase):
    def test_round_trip(self):
        net = torch.nn.Linear(512, 256)
        weight = net.weight.detach().clone()
        bias = net.bias.detach().clone()
        asr = torch.randn(256, 512, dtype=torch.float16)
        before = asr.clone()
        engine = SimpleNamespace(
            voice=SimpleNamespace(net=net),
            asr=SimpleNamespace(weights={"encoder.layers.1.weight": asr}),
        )
        bank = SharedWeights(engine)
        self.assertEqual(net.weight.data_ptr(), asr.data_ptr())
        for _ in range(12):
            with torch.inference_mode():
                bank.activate("asr")
                self.assertTrue(torch.equal(asr, before))
            bank.activate("voice")
            self.assertTrue(torch.equal(net.weight, weight))
            self.assertTrue(torch.equal(net.bias, bias))
