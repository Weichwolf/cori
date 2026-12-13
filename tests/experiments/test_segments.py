# SPDX-License-Identifier: GPL-3.0-only
"""Phone alignment, masking and text-only timing checks."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class SegmentTests(unittest.TestCase):
    def test_word_targets(self):
        from training.fit.segment_trials import match
        x = np.zeros((4, 8))
        x[:, 2] = [1, 2, 2, 3]
        x[:, 7] = [1, 0, 1, 0]
        labels = [["a", "b"], ["b", "d", "c"]]
        result = match(x, labels, [[5, 6], [3, 4, 5]], {"a": 1, "b": 2, "c": 3})
        np.testing.assert_equal(result, [[5, 11], [6, 0], [0, 12], [0, 0]])

    def test_compact(self):
        from training.fit.segment_trials import compact
        from inference.models.control_frames import expand
        counts = np.array([6, 3, 4, 8, 4, 15])
        x = np.zeros((6, 10))
        x[:, 2] = [1, 2, 2, 1, 3, 1]
        x[:, 7] = [0, 1, 0, 0, 1, 0]
        result = compact(expand(x, counts), 1)
        np.testing.assert_equal(result[:, -1], [3, 4, 4])
        np.testing.assert_equal(result[:, 7], [1, 0, 1])

    def test_padding(self):
        import torch
        from inference.models.reading_segments import Segments, WIDTH, STRESS_WIDTH
        net = Segments(5, 16, True, True).eval()
        with torch.no_grad():
            net.output.weight.fill_(.1)
        x = torch.zeros(2, 13, 11+WIDTH+STRESS_WIDTH)
        valid = torch.arange(13) < torch.tensor([[13], [4]])
        x[..., -1] = 5*valid
        words = torch.zeros_like(valid, dtype=torch.long)
        vectors = torch.randn(1, 768)
        result = net(x, valid, vectors, words)
        single = net(x[1:, :4], valid[1:, :4], vectors, words[1:, :4])
        self.assertTrue(result.isfinite().all())
        self.assertFalse(result[1, 4:].any())
        torch.testing.assert_close(result[1, :4], single[0])

    def test_breaks_preserved(self):
        from inference.models.reading_segments import Segments, WIDTH, STRESS_WIDTH, adjust
        params = dict(size=4, width=16, semantic=False, stress=True)
        net = Segments(**params)
        net.output.bias.data.fill_(.2)
        models = [dict(params=params, weights=net.state_dict())]
        x = np.zeros((7, 10+WIDTH+STRESS_WIDTH))
        x[:, 2] = [1, 2, 3, 1, 2, 3, 1]
        x[:, 7] = [0, 1, 0, 0, 1, 0, 0]
        clock = np.array([6, 5, 5, 24, 5, 5, 15])
        np.testing.assert_equal(adjust("One, two.", x, clock, 1, models), [6, 6, 6, 24, 6, 6, 15])
        np.testing.assert_equal(adjust("One two.", x, clock, 1, models, 0), clock)
        with self.assertRaises(ValueError):
            adjust("One.", x, clock, 1, models)

    def test_mismatched_phones_still_constrain_total_duration(self):
        import torch
        from training.fit.segment_trials import cost
        predicted = torch.zeros((1, 4), requires_grad=True)
        lengths = torch.tensor([[3., 5., 4., 1.]])
        targets = torch.tensor([[[3., 8.], [5., 0.], [0., 7.], [0., 0.]]])
        valid = torch.tensor([[True, True, True, False]])
        ids = torch.tensor([[0, 0, 1, 0]])
        loss, stats = cost(predicted, lengths, targets, valid, ids, 2)
        self.assertEqual(stats.tolist(), [0., 2., 3., 2., 12., 15.])
        loss.backward()
        self.assertLess(predicted.grad[0, 2], 0)
        self.assertEqual(predicted.grad[0, 3], 0)
