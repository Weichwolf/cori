# SPDX-License-Identifier: GPL-3.0-only
"""Flow matching invariants on synthetic inputs."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestFlow(unittest.TestCase):
    def test_replay_and_quiet_gate(self):
        import torch
        from inference.models.reading_flow import Flow
        net = Flow(8)
        mel = torch.zeros(1, 16, 80)
        mel[:, :4] = -6
        valid = torch.arange(16)[None] < 12
        before = torch.random.get_rng_state()
        with torch.no_grad():
            first = net.sample(mel, valid, .5)
            second = net.sample(mel, valid, .5)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first[:, :4], mel[:, :4]))
        self.assertTrue(torch.equal(first[:, 12:], mel[:, 12:]))
        self.assertGreater((first-mel).abs().max().item(), 0.)

    def test_padding_does_not_affect_velocity(self):
        import torch
        from inference.models.reading_flow import Flow
        net = Flow(8)
        mel = torch.randn(2, 24, 80)
        noise = torch.randn_like(mel)
        t = torch.rand(2, 1, 1)
        valid = torch.arange(24)[None] < 15
        pred = net(mel, valid, noise, t)
        cropped = net(mel[:, :15], valid[:, :15], noise[:, :15], t)
        torch.testing.assert_close(pred[:, :15], cropped)
        pred[:, :15].square().mean().backward()
        self.assertTrue(net.project.weight.grad.abs().sum() > 0)

    def test_pitch_control_and_unvoiced_frames(self):
        import torch
        from inference.models.reading_flow import Flow
        net = Flow(8, pitched=True)
        prosody = torch.tensor([[[-1., 1.], [1., 1.], [1., 0.]]])
        bins = net.conditioning(prosody)
        self.assertEqual(bins.shape, (1, 3, 64))
        self.assertLess(bins[0, 0].argmax(), bins[0, 1].argmax())
        self.assertFalse(bins[0, 2].any())
        with self.assertRaises(ValueError):
            net.sample(torch.zeros(1, 3, 80), torch.ones(1, 3, dtype=torch.bool), .5)

    def test_protection_interpolates_same_sample(self):
        import torch
        from inference.models.reading_flow import Flow
        net = Flow(8, pitched=True)
        mel = torch.zeros(1, 12, 80)
        prosody = torch.ones(1, 12, 2)
        valid = torch.ones(1, 12, dtype=torch.bool)
        with torch.no_grad():
            full = net.sample(mel, valid, .5, prosody=prosody)
            net.protect = True
            upper = net.sample(mel, valid, .5, prosody=prosody)
        self.assertFalse(upper[..., :21].any())
        torch.testing.assert_close(upper[..., 30], full[..., 30]/2)
        torch.testing.assert_close(upper[..., 40:], full[..., 40:])
