# SPDX-License-Identifier: GPL-3.0-only
"""Check the residual and waveform training path without fitting any speech."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestColour(unittest.TestCase):
    def test_initial_identity_and_quiet_gate(self):
        import torch
        from inference.models.reading_colour import Colour
        x = torch.tensor([-7., -3.5, -1.]).view(1, 3, 1).expand(-1, -1, 80)
        for width in (0, 64):
            model = Colour(width)
            self.assertTrue(torch.equal(model(x), x))
            with torch.no_grad():
                (model.net[-1].bias if width else model.bias).fill_(20.)
            torch.testing.assert_close((model(x)-x)[0, :, 0], torch.tensor([0., .4, .8]))

    def test_replicated_tail(self):
        import torch
        from experiments.neural.voice_colour import batch
        ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, -1, -1]])
        rows = torch.arange(9.)[:, None]
        x, _, mask = batch(rows, rows, ids)
        self.assertEqual(x[0, -2:, 0].tolist(), [7., 7.])
        self.assertEqual(mask.nonzero()[:, 1].tolist(), [3, 4])

    def test_relative_metrics(self):
        import torch
        from experiments.neural.voice_colour import metrics
        target = torch.linspace(-3, 0, 800).reshape(1, 10, 80)
        mask = torch.arange(10)[None] < 8
        target[:, 0] = -7
        x = target+.25
        x[:, 0] = x[:, 8:] = 6
        expected = torch.zeros(1, 7)
        expected[:, 4] = .25
        torch.testing.assert_close(metrics(x, target, mask), expected)
        self.assertFalse(metrics(x, target, ~torch.ones_like(mask)).any())

    def test_waveform_gradient(self):
        import torch
        from experiments.neural.voice_colour import analyse, SIZE, slaney
        from inference.models.vocoder import CHECKPOINT, Vocoder
        if not CHECKPOINT.exists():
            self.skipTest("No local vocoder")
        decoder = Vocoder("cpu")
        x = torch.full((1, 12, 80), -4., requires_grad=True)
        audio = decoder.synthesize(x)
        torch.testing.assert_close(audio, decoder(x))
        mel = analyse(audio, torch.hann_window(SIZE), slaney())
        self.assertEqual(mel.shape, x.shape)
        mel.mean().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)
