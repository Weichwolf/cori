# SPDX-License-Identifier: GPL-3.0-only

import unittest

import torch

from experiments.evaluation.turn_register import edges
from experiments.neural.turn_register import errors
from inference.models.reading_turn_register import adjust, features, network


class TurnRegisterTest(unittest.TestCase):
    def test_split_interruption_without_crossing_sentences(self):
        text = '“I tried,” she said, “to help.” I waited.'
        self.assertEqual(list(edges(text)), [(0, 2, 4, False), (2, 4, 6, True)])

    def test_carry_in_and_unmixed_bypass(self):
        net = network(7, 4)
        with torch.no_grad():
            net[-2].bias.fill_(.5)
        cfg = dict(size=7, width=4, states=[net.state_dict()])
        rows = torch.zeros(6, 3)
        base = torch.zeros(6, 5)
        offset = torch.zeros(6)
        text = 'I tried,” she said. I waited.'
        result = adjust(rows, base, offset, [4, 2], text, True, cfg)
        self.assertTrue((result[:4] > 0).all())
        self.assertTrue((result[4:] == 0).all())
        self.assertTrue((offset == 0).all())
        self.assertTrue((adjust(rows, base, offset, [4, 2], text, False, cfg) == 0).all())

    def test_feature_masks_and_mean_edge(self):
        base = torch.tensor([[0., .5, 1., 2., 0.], [0., 1., 1., 0., 0.]])
        x, sizes = features(torch.zeros(2, 1), base, torch.tensor([.5, 0.]), [True, False])
        self.assertEqual(sizes, [1, 1])
        self.assertEqual(x[:, 6].tolist(), [1., 0.])
        mask = torch.tensor([[True, False], [True, True]])
        y = torch.tensor([[.5, 0.], [.25, .75]])
        point, edge = errors(torch.zeros(2), y, mask, torch.tensor([[0, 1]]))
        self.assertEqual(float(edge), 0.)
        self.assertGreater(float(point), 0.)
