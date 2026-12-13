# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import torch

from inference.models.reading_delivery import CUES, Delivery, context, gains, pause_mask, predict, regions


class DeliveryTest(unittest.TestCase):
    def test_neighbours_do_not_wrap(self):
        rows, _ = regions('“Wait!” she cried.')
        self.assertEqual(len(rows), 2)
        x = context(rows, True)
        self.assertTrue(torch.equal(x[0, :CUES], x[1, CUES:2*CUES]))
        self.assertTrue(torch.equal(x[1, :CUES], x[0, 2*CUES:]))
        self.assertFalse(x[0, CUES:2*CUES].any())
        self.assertFalse(x[1, 2*CUES:].any())

    def test_independent_gradients(self):
        net = Delivery(False, True, 48).eval()
        net(torch.ones(3, CUES))[:, 2].sum().backward()
        grad = net.hidden[0].weight.grad.reshape(6, -1)
        self.assertTrue(grad[2].any())
        self.assertFalse(grad[[0, 1, 3, 4, 5]].any())

    def test_pause_interior(self):
        active = np.array([False]*23+[True]+[False]*24)
        np.testing.assert_array_equal(np.flatnonzero(pause_mask(active, 160, 16000)),
                                      np.arange(31, 41))

    def test_gain_separation(self):
        rows = [(0, 1, []), (1, 2, [])]
        values = np.zeros((2, 6))
        values[0, 4:] = 1, -1
        active = np.array([True]+[False]*40+[True])
        db = gains(rows, values, np.r_[np.zeros(41), 1], active)
        self.assertEqual((db[0], db[1], db[20], db[-1]), (3, 0, -8, 0))

    def test_ensemble(self):
        args = dict(neighbours=True, separate=False, width=48)
        model = Delivery(**args)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(2)
        config = dict(args=args, states=[model.state_dict()])
        before = torch.random.get_rng_state()
        _, values = predict('Hello.', False, config)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        np.testing.assert_array_equal(values, np.ones((1, 6)))
