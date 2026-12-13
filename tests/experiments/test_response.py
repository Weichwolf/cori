# SPDX-License-Identifier: GPL-3.0-only
"""Check the playback correction and training-only response measurements."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural playback")
class Response(unittest.TestCase):
    def test_bounded_and_masked(self):
        import torch
        from inference.models.reading_response import adjust, network, CENTS
        pitch = torch.tensor([[.1, .2, .3, .1]])
        valid = torch.tensor([[True, True, True, False]])
        net = network(16)
        self.assertTrue(torch.equal(adjust([net], pitch, valid.float(), valid), pitch))
        with torch.no_grad():
            net[-2].bias.fill_(10.)
        output = adjust([net], pitch, valid.float(), valid)
        torch.testing.assert_close((output-pitch)*CENTS, valid.float()*100)

    def test_no_future_padding(self):
        import torch
        from inference.models.reading_response import features
        p = torch.tensor([[.1, -.1, .4, 1.]])
        mask = torch.tensor([[True, True, True, False]])
        short = features(p[:, :3], torch.ones_like(p[:, :3]), mask[:, :3])
        long = features(p, torch.ones_like(p), mask)
        torch.testing.assert_close(short, long[:, :3])

    @unittest.skipUnless(find_spec("parselmouth"), "Pitch measurement")
    def test_cents_slope(self):
        import numpy as np
        from experiments.neural.response_trials import response
        steps = np.array([-100., 0., 100.])[:, None]*np.array([1., .5, -1., 3.])
        hz = 200*2**(steps/1200)
        np.testing.assert_allclose(response(hz), [1., .5, 0., 1.5])

    @unittest.skipUnless(find_spec("parselmouth"), "Pitch measurement")
    def test_mel_context(self):
        import torch
        from experiments.neural.response_mel import context
        mel = torch.tensor([[[0.], [2.]], [[4.], [6.]]])
        self.assertEqual(context(mel).tolist(), [[[3., 3., 4.], [3., 4., 4.]],
                                                 [[5., 5., 6.], [5., 6., 6.]]])

    @unittest.skipUnless(find_spec("parselmouth"), "Pitch measurement")
    def test_modulation(self):
        import numpy as np
        from experiments.neural.response_audit import components
        t = np.arange(125)*.01161
        t = t[(t < .3) | (t > .6)]
        values = 85*np.sin(2*np.pi*4*t+.2)+11
        amp, phase = components(t, 4, values)
        self.assertAlmostEqual(amp, 85.)
        self.assertAlmostEqual(phase, np.degrees(.2))
