# SPDX-License-Identifier: GPL-3.0-only
"""Flow matching invariants on synthetic inputs."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestFlow(unittest.TestCase):
    def test_replay_and_quiet_gate(self):
        import torch
        from reading_flow import Flow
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
        from reading_flow import Flow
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
