# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch
from torch import nn

from experiments.neural.voiced_spectrum import Correction, basis
from inference.models.vocoder import RATE, SIZE


class SpectrumTest(unittest.TestCase):
    def test_basis_support(self):
        weights = basis()
        hz = torch.fft.rfftfreq(SIZE, 1/RATE)
        self.assertTrue((weights >= 0).all())
        self.assertTrue((weights[hz >= 8500] == 0).all())
        active = weights[hz <= 7000].sum(-1)
        torch.testing.assert_close(active, torch.ones_like(active))

    def test_export_matches_training_and_keeps_phase(self):
        for adaptive in (False, True):
            head = nn.Linear(4, SIZE+2)
            model = Correction(head, adaptive)
            x = torch.randn(2, 10, 4)
            self.assertEqual(model.gain.weight.requires_grad, adaptive)
            self.assertTrue(torch.equal(torch.cat(model(x)[:2], -1), head(x)))
            with torch.no_grad():
                model.gain.bias.uniform_(-.2, .2)
                if adaptive:
                    model.gain.weight.uniform_(-.1, .1)
            merged = nn.Linear(4, SIZE+2)
            merged.load_state_dict(model.merged())
            torch.testing.assert_close(merged(x), torch.cat(model(x)[:2], -1))
            for a, b in zip(head.parameters(), merged.parameters(), strict=True):
                self.assertTrue(torch.equal(a[SIZE//2+1:], b[SIZE//2+1:]))
