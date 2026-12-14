# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from experiments.neural.vits_warm_timing import phone_share_loss


class VitsWarmTiming(unittest.TestCase):
    def test_word_scaling_and_gap_changes_preserve_phone_shares(self):
        mapping = torch.tensor([[0, 1, 1, 2, 3, 3, 4, 0]])
        valid = torch.tensor([[True]*7+[False]])
        words = torch.tensor([[False, True, False, True, False]])
        targets = torch.ones(1, 5)
        parent = torch.tensor([[1., 5., 2., 2., 4., 3., 1., 1.]])
        longer = torch.tensor([[1., 10., 4., 7., 6., 4.5, 2., 9.]])
        loss = phone_share_loss(longer, parent, mapping, targets, valid, words)
        self.assertAlmostEqual(loss.item(), 0.)

        longer[0, 1:3] = torch.tensor([8., 6.])
        loss = phone_share_loss(longer, parent, mapping, targets, valid, words)
        self.assertGreater(loss.item(), .01)
