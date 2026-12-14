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

    def test_attribution_uses_only_adjacent_narration(self):
        from inference.models.reading_turn_register import CUES, attribution

        parts = torch.arange(5*9, dtype=torch.float32).reshape(5, 9)
        x = attribution(parts, [2, 2, 2, 2, 1], "he cried she whispered come here he said now".split(), True)
        self.assertEqual(x[:, 7:9].tolist(), [[1, 0], [1, 0], [1, 1], [0, 1], [0, 1]])
        self.assertEqual(x[:, 7+len(CUES):9+len(CUES)].tolist(), [[1, 0], [0, 0], [1, 1], [0, 0], [0, 1]])
        torch.testing.assert_close(x[2, -2:], (parts[1, 7:]+parts[3, 7:])/2)
        torch.testing.assert_close(x[0, -2:], parts[1, 7:])

    def test_attribution_stops_at_sentence_boundary(self):
        net = network(23, 1)
        with torch.no_grad():
            net[0].weight.zero_()
            net[0].bias.zero_()
            net[0].weight[0, 15] = 1
            net[-2].weight.fill_(1.)
        cfg = dict(size=23, width=1, states=[net.state_dict()], attribution=True)
        text = '“Come here,” she said. “Come here,” he said.'
        result = adjust(torch.zeros(8, 2), torch.zeros(8, 5), torch.zeros(8), [4, 4], text, False, cfg)
        self.assertTrue((result[:2] > 0).all())
        self.assertTrue((result[2:] == 0).all())

    def test_reporting_group_ignores_quoted_pronouns(self):
        from experiments.evaluation.turn_attribution import reporting

        text = '“He went,” said her mother, “and she followed.”'
        words = "he went said her mother and she followed".split()
        self.assertEqual(list(reporting(text, words)), [(2, "she"), (5, "she")])
