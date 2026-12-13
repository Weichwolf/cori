# SPDX-License-Identifier: GPL-3.0-only
"""Verify generator isolation, layer selection and spectral motion masks."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestAdaptedVocoder(unittest.TestCase):
    def test_motion(self):
        import torch
        from experiments.neural.adapt_vocoder import flux
        target = torch.zeros(1, 24, 80)
        valid = torch.arange(24)[None] < 16
        output = target+1.
        output[:, 16:] = 4.
        self.assertEqual(float(flux(output, target, valid)), 0.)
        output[:, 6] = 3.
        self.assertGreater(float(flux(output, target, valid)), 0.)

    def test_selection(self):
        from types import SimpleNamespace
        from experiments.neural.adapt_vocoder import layers
        names = ("conv_pre", "ups.1", "resblocks.5.convs1.2", "ups.2", "resblocks.8.convs2.1",
                 "ups.3", "resblocks.11.convs2.0", "conv_post")
        decoder = SimpleNamespace(layers=dict.fromkeys(names))
        self.assertEqual(tuple(layers(decoder, 1)), names[5:])
        self.assertEqual(tuple(layers(decoder, 2)), names[3:])
        self.assertEqual(tuple(layers(decoder, 4)), names)
        with self.assertRaises(ValueError):
            layers(decoder, 0)

    def test_isolated_playback(self):
        import torch
        from inference.models.vocoder import CHECKPOINT
        from inference.cli import vocoder
        if not CHECKPOINT.exists():
            self.skipTest("No local vocoder")
        with torch.inference_mode():
            original = vocoder("cpu")
            mel = torch.full((1, 12, 80), -4.)
            audio = original(mel)
            weight, bias = original.layers["conv_post"]
            state = {"generator": {"conv_post": (weight, bias+.1)}}
            other = vocoder("cpu", state)
            self.assertIs(original.layers["conv_pre"], other.layers["conv_pre"])
            self.assertFalse(torch.equal(other(mel), audio))
            torch.testing.assert_close(vocoder("cpu", {})(mel), audio, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                original.adapted({"conv_post": (weight, weight)})
            with self.assertRaises(ValueError):
                original.adapted({"missing": (weight, bias)})
