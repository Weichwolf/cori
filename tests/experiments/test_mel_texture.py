# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from experiments.neural.mel_texture import directions, distance, packed


class TextureTest(unittest.TestCase):
    def test_distribution_is_local_and_level_independent(self):
        gen = torch.Generator().manual_seed(717)
        x = torch.randn(2, 53, 80, generator=gen)
        filters = directions(18, gen, "cpu")
        mask = torch.ones(2, 53, dtype=torch.bool)
        mask[:, :4] = mask[:, -4:] = False
        self.assertEqual(float(distance(x, x, mask, filters)), 0)
        self.assertLess(float(distance(x, x+2, mask, filters)), 1e-5)
        changed = x.clone()
        changed[0, 10:25, 25:35] *= 3
        self.assertGreater(float(distance(x, changed, mask, filters)), .01)

    def test_padding_silence_and_no_support(self):
        a = torch.zeros(23, 80)
        b = torch.zeros(17, 80)
        b[8] = -9
        x, y, mask = packed([(a, a), (b, b)])
        self.assertEqual(mask.sum(1).tolist(), [15, 8])
        self.assertFalse(mask[1, 8])
        y[1, 17:] = 10
        d = distance(x, y, mask, directions(4, None, "cpu"))
        self.assertEqual(float(d), 0)
        self.assertEqual(float(distance(x, y, mask & False, directions(4, None, "cpu"))), 0)
