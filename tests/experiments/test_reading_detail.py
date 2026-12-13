# SPDX-License-Identifier: GPL-3.0-only
"""Padding, spectral gradients and localized vowel correction."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestDetail(unittest.TestCase):
    def test_mask(self):
        import torch
        from inference.models.reading_detail import Detail, Critic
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
        from experiments.neural.detail_trials import costs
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
        from inference.models.reading_vowel import revise
        phones = ["s", "aj", "d"]*2
        revise(phones, np.array([1, 0, 0]*2), [(0, 18, 0, 6, ["said", "side"], ".", "")])
        self.assertEqual(phones, ["s", "ɛ", "d", "s", "aj", "d"])

    def test_local_change(self):
        import torch
        from inference.models.reading_vowel import Vowel
        from inference.models.control_frames import context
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

    def test_nasal_endings(self):
        from experiments.neural.contrast_trials import nasals
        lex = {"thin": ("θ", "ɪ", "n"), "thing": ("θ", "ɪ", "n"),
               "ring": ("ɹ", "ɪ", "n"), "sing": ("s", "ɪ", "ŋ")}
        variants = {"ring": ("ɹ", "ɪ", "ŋ")}
        self.assertEqual(nasals(lex, variants), {**variants, "thing": ("θ", "ɪ", "ŋ")})
        self.assertNotIn("thing", variants)

    def test_unrounded_training(self):
        from inference.models.reading_vowel import exclude_rounded
        labels = ["k", "aj", "t", "k", "aj", "n", "d"]
        exclude_rounded(labels, np.array([1, 0, 0, 1, 0, 0, 0]),
                        [(0, 30, 0, 7, ["quite", "kind"], ".", "")])
        self.assertEqual(labels, ["w", "aj", "t", "k", "aj", "n", "d"])

    def test_coda_context(self):
        import torch
        from inference.models.reading_vowel import mask_coda, PlainStop
        from inference.models.control_frames import context
        vocab = {"#":1, "k":2, "aj":3, "t":4, "w":5}
        selector = PlainStop(vocab)
        ids = (2, 3, 4, 1)
        def features(labels, onset):
            return torch.tensor(context(labels.split(), onset, vocab)).float()
        x = features("k aj t", [1, 0, 0])
        y = mask_coda(x, ids)
        self.assertEqual((x != y).sum().item(), 2)
        self.assertEqual(y[:, 2].tolist(), [2, 3, 4])
        self.assertEqual([y[0, 4], y[1, 3]], [1, 1])
        self.assertTrue(selector.matches(x)[0, 2])
        for other in (features("k w aj t", [1, 0, 0, 0]), features("k aj t", [0, 0, 0]),
                      features("k aj t", [1, 1, 0]), features("k aj t", [1, 0, 1])):
            torch.testing.assert_close(mask_coda(other, ids), other)
