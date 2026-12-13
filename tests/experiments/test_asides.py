# SPDX-License-Identifier: GPL-3.0-only
"""Check shared timing slots and the frame allocation used in the CLI."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class AsideTests(unittest.TestCase):
    def test_only_short_units_between_two_commas(self):
        from inference.models.reading_asides import windows
        parts = [(["one"], ";"), (["two"], ","), (["three", "four"], ","),
                 (["five"]*5, ","), (["six"], "."), (["seven"], ",")]
        self.assertEqual(list(windows(parts)), [(1, 2, [2, 3, 4, 6, -1, -1, 7, 8])])

    def test_shared_word_and_gap_gradients(self):
        import torch
        from inference.models.reading_asides import merge, sharing, windows
        keys = [row for _, _, row in windows([(["a"], ",")]*4+[(["b"], ".")])]
        x = torch.arange(24.).view(3, 8).requires_grad_()
        result = merge(x, sharing(keys))
        self.assertEqual(result[:, 3:6].count_nonzero(), 0)
        self.assertEqual(result[0, 6], 7.5)
        self.assertEqual(result[1, 1], 7.5)
        shared = result[[0, 1, 2], [7, 2, 0]]
        torch.testing.assert_close(shared, torch.full((3,), 11.))
        shared[0].backward()
        torch.testing.assert_close(x.grad.flatten()[[7, 10, 16]], torch.full((3,), 1/3))

    def test_speech_floor_and_fixed_gaps(self):
        import torch
        from inference.models.reading_asides import HOP, correct, sharing
        slots = sharing([[0, 1, 2, -1, -1, -1, 3, 4]])
        phones = torch.tensor([[2., -1., 1., 0., 0., 0., -1., 1.]])
        base = torch.tensor([[4., 8., 2., 0., 0., 0., 2., 2.]])*HOP
        out = correct(torch.full_like(base, -10.), base, phones, slots, "speech")
        torch.testing.assert_close(out, base)

    def test_only_selected_word_and_pauses_change(self):
        import torch
        from inference.models.reading_asides import Aside, adjust
        phones = np.zeros((9, 8))
        phones[1::2, 7] = 1
        phones[1::2, 2] = 2
        counts = np.full(9, 10)
        model = Aside(4)
        with torch.no_grad():
            model.head[-1].bias[[1, 2, 6]] = torch.tensor([-10., 1., -10.])
        cfg = dict(size=4, mode="whole", states=[model.state_dict()])
        with patch('inference.models.reading_punctuation.features', return_value=torch.ones(2, 4)):
            result = adjust("One, two, three. Four.", phones, counts, 0, [2, 4, 6], cfg)
        self.assertEqual(result.tolist(), [10, 10, 0, 13, 0, 10, 10, 10, 10])
        self.assertTrue((counts == 10).all())
