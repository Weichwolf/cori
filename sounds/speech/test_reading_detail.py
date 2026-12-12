# SPDX-License-Identifier: GPL-3.0-only
"""Padding, spectral gradients and localized vowel correction."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestDetail(unittest.TestCase):
    def test_mask(self):
        import torch
        from reading_detail import Detail, Critic
        x = torch.linspace(-5, -1, 32*80).reshape(1, 32, 80)
        valid = torch.arange(32)[None] < 24
        net = Detail(8)
        torch.testing.assert_close(net(x, valid), x)
        with torch.no_grad():
            net.output.weight.fill_(.1)
        for model in (net, Critic()):
            full = model(x, valid)
            torch.testing.assert_close(full[:, :24], model(x[:, :24], valid[:, :24]))
        torch.testing.assert_close(net(x, valid)[:, 24:], x[:, 24:])

    def test_costs(self):
        import torch
        from tools.detail_trials import costs
        x = torch.zeros(1, 24, 80)
        active = torch.arange(24)[None] < 16
        y = x.clone()
        y[:, 16:] = -5.
        torch.testing.assert_close(costs(x, y, active), torch.zeros(3))
        y[:, 6] = .8
        x.requires_grad_()
        values = costs(x, y, active)
        self.assertTrue((values > 0).all())
        values.sum().backward()
        self.assertFalse(x.grad[:, 16:].any())

    def test_revise_said(self):
        from reading_vowel import revise
        phones = ["s", "aj", "d"]*2
        revise(phones, np.array([1, 0, 0]*2), [(0, 18, 0, 6, ["said", "side"], ".", "")])
        self.assertEqual(phones, ["s", "ɛ", "d", "s", "aj", "d"])

    def test_local_change(self):
        import torch
        from reading_vowel import Vowel
        from control_net import context
        vocab = {"s":1, "aj":2, "d":3}
        vowel = Vowel(vocab)
        x = torch.tensor(context(["s", "aj", "d"], [1, 0, 0], vocab)).float()
        with torch.no_grad():
            vowel.change.fill_(1.)
        z = torch.zeros(3, 160)
        actual = vowel(z, x).view(3, 5, 32)
        self.assertEqual(actual.sum().item(), 96)
        self.assertTrue(actual[0, 3].all() and actual[1, 2].all() and actual[2, 1].all())
        for boundaries in ([1, 1, 0], [1, 0, 1]):
            other = torch.tensor(context(["s", "aj", "d"], boundaries, vocab)).float()
            torch.testing.assert_close(vowel(z, other), z)
