# SPDX-License-Identifier: GPL-3.0-only
"""Check reporting clause conditioning and sample-accurate gain application."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class RelativeTests(unittest.TestCase):
    def test_quote_scope(self):
        from inference.models.reading_relative import spans
        rows = list(spans('“Stop!” she cried. “Go on,” he said, turning round.'))
        self.assertEqual([r[:3] for r in rows], [(0, 1, 3), (3, 5, 7)])
        self.assertTrue(all(r[3][0] for r in rows))
        self.assertEqual(list(spans('He said nothing.')), [])
        self.assertEqual(list(spans('That was it." she said.', True))[0][:3], (1, 3, 5))

    def test_gain_bounds_and_clock(self):
        import torch
        from inference.models.reading_relative import Relative, envelope, STEP
        net = Relative(4)
        with torch.no_grad():
            net.net[-1].bias.fill_(-1)
        config = dict(width=4, tags=True, states=[net.state_dict()])
        frames = torch.zeros(1, 90, 12)
        frames[0, ::30, 7] = 1
        frames[0, ::30, -1] = -1
        self.assertIsNone(envelope('“Go!” Mary ran.', frames, config))
        level = envelope('“Go!” she said.', frames, config)
        self.assertEqual(len(level), 90*STEP)
        self.assertEqual(level[0], 1)
        self.assertGreater(level.min(), .44)
        self.assertLess(level[45*STEP], .6)
        self.assertLess(level.diff().abs().max(), .001)
        with self.assertRaises(ValueError):
            envelope('“Go now!” she said.', frames, config)

    def test_stream_envelope(self):
        import torch
        import numpy as np
        from inference.playback.reading_stream import STEP, pcm, BLOCK
        n = BLOCK*3
        mel = torch.zeros(1, n, 80)
        gain = torch.linspace(.2, .8, STEP*n)
        def decode(x):
            return torch.ones(1, x.shape[1]*STEP)
        samples = np.frombuffer(b"".join(pcm(mel, decode, gain=gain)), dtype="<i2")
        np.testing.assert_allclose(samples[256:-256], gain.numpy()[256:-256]*32000, atol=1)
