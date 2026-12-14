# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from inference.models.reading_turn_contours import network, predict


class TurnContoursTest(unittest.TestCase):
    @torch.no_grad()
    def test_mean_preserved_per_role_on_supported_clock(self):
        rows = torch.zeros(6, 4)
        base = torch.ones(6, 5)*3
        base[1, -1] = 0
        base[2, -2:] = 0
        model = network(12, 2)
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].weight[0, 1] = 1
            model[3].weight[0, 0] = 1
        cfg = dict(size=12, width=2, states=[model.state_dict()])
        y = predict(rows, base, torch.zeros(6), [3, 2, 1], True, cfg)
        self.assertGreater(float(y.abs().sum()), .01)
        self.assertAlmostEqual(float(2*y[0]+y[1]), 0, places=6)
        self.assertAlmostEqual(float(y[3]+y[4]), 0, places=6)
        self.assertEqual(float(y[2]), 0)
        self.assertEqual(float(y[5]), 0)
