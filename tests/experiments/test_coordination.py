# SPDX-License-Identifier: GPL-3.0-only
"""Contracts for shared sentence timing, pitch and level models."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class CoordinationTests(unittest.TestCase):
    def test_sentence_boundaries(self):
        from inference.models.reading_coordination import lengths
        self.assertEqual(lengths("Go now, please. Why? No! Wait"), [3, 1, 1, 1])

    def test_identity_and_padding(self):
        import torch
        from inference.models.reading_coordination import Coordination, WIDTH
        x = torch.randn(1, 5, WIDTH+4)
        valid = torch.tensor([[True, True, True, False, False]])
        for shared in (True, False):
            net = Coordination(shared).eval()
            with torch.no_grad():
                self.assertFalse(net(x, valid).any())
                for head in net.heads:
                    head.output[-1].weight.normal_(std=.1)
                out = net(x, valid)
                torch.testing.assert_close(net(x[:, :3], valid[:, :3]), out[:, :3])
                self.assertFalse(out[:, 3:].any())

    def test_missing_pitch_does_not_enter_movement(self):
        import torch
        from experiments.neural.coordination_trials import errors
        y = torch.zeros(2, 4, 4)
        mask = torch.ones_like(y)
        mask[:, 1, 1:3] = 0
        pred = y.clone()
        pred[:, 1, 1:3] = 9
        loss, measures = errors(pred, y, mask, .5)
        self.assertEqual(float(loss), 0)
        self.assertFalse(measures.any())

    def test_timing_with_legacy_pitch_only_cadence(self):
        import torch
        from inference.models.reading_cadence import Cadence, adjust, gain
        from inference.models.reading_coordination import Coordination
        from inference.models.control_frames import expand
        from inference.models.vocoder import STEP
        model = Coordination(True)
        with torch.no_grad():
            model.heads[0].output[-1].bias.fill_(.5)
        joint = dict(shared=True, states=[model.state_dict()], scale=[1.]*4)
        config = dict(width=8, states=[Cadence(8).state_dict()], scale=[0, 0, 1, 0],
                      silence=1, coordination=joint)
        phones = np.zeros((5, 8))
        phones[:, 2] = [1, 2, 1, 2, 1]
        phones[[1, 3], 7] = 1
        counts = np.array([5, 18, 20, 18, 5])
        text = "One, two."
        updated, shift = adjust(text, phones, counts, 1, config)
        np.testing.assert_array_equal(updated, [5, 20, 20, 20, 5])
        self.assertEqual(len(shift), updated.sum())
        self.assertGreater(shift.max(), .1)
        db = gain(text, expand(phones, updated), config)
        self.assertEqual(len(db), updated.sum()*STEP)
        self.assertTrue((db.reshape(-1, STEP)[25:45] == 0).all())
        self.assertGreater(db.max(), 1.)

    def test_clock_matches_word_retiming(self):
        from experiments.neural.coordination_clock import clock_error
        from inference.models.reading_prominence import retime
        counts = np.array([5, 7, 10])
        for correction in (0., .001, -.12, .28, .48):
            expected = retime(counts, correction).sum()
            row = clock_error(np.array([counts.sum()]), np.zeros(1), np.array([correction]), 1)[0]
            self.assertEqual(bool(row[0]), expected != counts.sum())
            self.assertAlmostEqual(row[2], abs(np.log(expected/counts.sum())))
