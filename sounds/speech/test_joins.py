# SPDX-License-Identifier: GPL-3.0-only
"""Comma timing must preserve phone order, shared words and unrelated gaps."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class JoinTests(unittest.TestCase):
    def test_single_word_between_commas_has_one_budget(self):
        import torch
        from reading_joins import combine
        x = torch.tensor([[1., 2., 3.], [5., 6., 7.], [9., 10., 11.], [13., 14., 15.]])
        out = combine(x, torch.tensor([False, True, True, False]))
        self.assertEqual(out.tolist(), [[1, 2, 4], [4, 6, 8], [8, 10, 11], [13, 14, 15]])

    def test_selected_training_rows_keep_neighbours(self):
        import torch
        from reading_joins import combine
        x = torch.arange(18.).view(6, 3)
        links = torch.tensor([False, True, True, False, False, True])
        ids = torch.tensor([5, 0, 2, 3, 1])
        windows = ((ids[:, None]+torch.arange(-1, 2)) % len(x)).flatten()
        torch.testing.assert_close(combine(x[windows], links[windows])[1::3], combine(x, links)[ids])

    def test_floor_and_gate(self):
        import torch
        from reading_joins import HOP, corrected
        logits = torch.tensor([[-10., -10., -10., 10.], [-10., -10., -10., -10.]])
        base = torch.tensor([[4., 21., 4.], [4., 21., 4.]])*HOP
        sizes = torch.full((2, 2), 2.)
        flags = torch.tensor([False, False])
        out = corrected(logits, base, sizes, flags, "gate")
        torch.testing.assert_close(out[:, ::2], base[:, ::2])
        torch.testing.assert_close(out[:, 1], torch.tensor([2., 21.])*HOP)
        gap = corrected(logits, base, sizes, flags, "gap")
        torch.testing.assert_close(gap[:, ::2], base[:, ::2])

    def test_only_comma_neighbours_change(self):
        import torch
        from reading_joins import Joins, adjust
        phones = np.zeros((9, 8))
        phones[1::2, 7] = 1
        phones[1::2, 2] = 2
        counts = np.full(9, 10)
        model = Joins(4)
        with torch.no_grad():
            model.duration.bias.copy_(torch.tensor([1., -1., -1., 0.]))
        cfg = dict(states=[model.state_dict()], size=4, mode="joint")
        with patch("reading_punctuation.features", return_value=torch.ones(2, 4)):
            result = adjust("One, two, three. Four.", phones, counts, 0, [2, 4, 6], cfg)
        self.assertEqual(result.tolist(), [10, 13, 0, 10, 0, 8, 10, 10, 10])
        self.assertTrue((counts == 10).all())

    def test_no_comma_is_identity(self):
        from reading_joins import adjust
        counts = np.array([3, 4, 5])
        self.assertIs(adjust("Wait.", None, counts, 0, [], {}), counts)
