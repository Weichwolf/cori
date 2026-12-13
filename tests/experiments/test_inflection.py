# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import patch

import numpy as np
import torch

from inference.models.reading_inflection import centered, inputs, offsets, Inflection, WIDTH
from inference.models.reading_modes import describe, layout


class InflectionTest(unittest.TestCase):
    def test_missing_half(self):
        y = torch.tensor([[[10., 20.], [30., 99.]]])
        valid = y < 90
        self.assertEqual(centered(y, valid).tolist(), [[[-10., 0.], [10., 0.]]])
        self.assertEqual(centered(y, ~valid).abs().sum(), 0)

    def test_punctuation_keeps_word_clock(self):
        units = layout('“Please, do not go!” she cried.')
        batch = [describe(units, 0)]
        count = len(batch[0][1])
        with patch('inference.models.reading_inflection.vectors', return_value=torch.ones(count, 768)):
            x, = inputs(batch, "cpu")
        self.assertEqual(x.shape, (4, WIDTH+768))
        self.assertTrue(x[0, WIDTH-1])
        self.assertFalse(x[1, WIDTH-1])

    def test_constant_offset_drops_out(self):
        ids = np.repeat([-1, 0, 1, 2], 8)
        active = np.ones(len(ids), bool)
        active[9] = False
        x = np.zeros(len(ids))
        change = offsets(ids, active, x, 0, np.array([[500., 500.], [500., 500.]]))
        self.assertFalse(change.any())
        y = offsets(ids, active, x, 0, np.array([[500., 500.], [-500., -500.]]))
        self.assertEqual((y.min(), y.max()), (-300., 300.))
        self.assertFalse(y[(ids < 0) | (ids >= 2) | ~active].any())

    def test_sparse_voice(self):
        y = offsets(np.zeros(3), np.ones(3, bool), np.ones(3), 0, [[3., 5.]])
        np.testing.assert_array_equal(y, np.zeros(3))

    def test_padding(self):
        net = Inflection(8, False, 2).eval()
        x = torch.randn(1, 4, WIDTH)
        valid = torch.tensor([[True, True, False, False]])
        with torch.no_grad():
            y = net(x, valid)
            x[:, 2:] = 99
            self.assertTrue(torch.equal(net(x, valid)[:, :2], y[:, :2]))

    def test_high_pitch_conditioning(self):
        from inference.models.reading_net import Reading
        net = Reading(12, width=32, attention=False, pitch_bins=True).eval()
        condition = []
        def capture(module, args):
            condition.append(args[0].detach().clone())
        net.condition.register_forward_pre_hook(capture)
        x = torch.zeros(2, 4, 16)
        valid = torch.ones(2, 4, dtype=torch.bool)
        h = torch.zeros(2, 4, 32)
        pitch = torch.tensor([2., 5.])[:, None].expand(2, 4)
        with torch.no_grad(), patch.object(net, "analyze", return_value=(
                h, pitch, (pitch, torch.full_like(pitch, 8.), torch.zeros_like(pitch)))):
            net(x, valid)
            net.hold_top_bin = True
            net(x, valid)
        self.assertTrue(torch.equal(condition[0][0], condition[1][0]))
        self.assertLess(float(condition[0][1, 0, -1]), .01)
        self.assertGreater(float(condition[1][1, 0, -1]), 3.9)
