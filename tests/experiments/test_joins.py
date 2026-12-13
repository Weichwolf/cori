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
        from inference.models.reading_joins import combine
        x = torch.tensor([[1., 2., 3.], [5., 6., 7.], [9., 10., 11.], [13., 14., 15.]])
        out = combine(x, torch.tensor([False, True, True, False]))
        self.assertEqual(out.tolist(), [[1, 2, 4], [4, 6, 8], [8, 10, 11], [13, 14, 15]])

    def test_selected_training_rows_keep_neighbours(self):
        import torch
        from inference.models.reading_joins import combine
        x = torch.arange(18.).view(6, 3)
        links = torch.tensor([False, True, True, False, False, True])
        ids = torch.tensor([5, 0, 2, 3, 1])
        windows = ((ids[:, None]+torch.arange(-1, 2)) % len(x)).flatten()
        torch.testing.assert_close(combine(x[windows], links[windows])[1::3], combine(x, links)[ids])

    def test_floor_and_gate(self):
        import torch
        from inference.models.reading_joins import HOP, corrected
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
        from inference.models.reading_joins import Joins, adjust
        phones = np.zeros((9, 8))
        phones[1::2, 7] = 1
        phones[1::2, 2] = 2
        counts = np.full(9, 10)
        model = Joins(4)
        with torch.no_grad():
            model.duration.bias.copy_(torch.tensor([1., -1., -1., 0.]))
        cfg = dict(states=[model.state_dict()], size=4, mode="joint")
        with patch('inference.models.reading_punctuation.features', return_value=torch.ones(2, 4)):
            result = adjust("One, two, three. Four.", phones, counts, 0, [2, 4, 6], cfg)
        self.assertEqual(result.tolist(), [10, 13, 0, 10, 0, 8, 10, 10, 10])
        self.assertTrue((counts == 10).all())

    def test_no_comma_is_identity(self):
        from inference.models.reading_joins import adjust
        counts = np.array([3, 4, 5])
        self.assertIs(adjust("Wait.", None, counts, 0, [], {}), counts)

    def test_link_routes_both_word_budgets_and_removes_gap(self):
        import torch
        from inference.models.reading_joins import HOP, connected
        clock = torch.tensor([[10., 4., 10.], [10., 25., 10.]])*HOP
        raw = torch.zeros(2, 9)
        raw[:, 2:4] = torch.tensor([-1., 1.])
        raw[:, 5] = 5
        phones = torch.ones(2, 2)
        flags = torch.tensor([False, False])
        args = raw, clock, phones, flags
        result = connected(*args, "guarded")
        torch.testing.assert_close(result[0], torch.tensor([7., 0., 14.])*HOP)
        torch.testing.assert_close(result[1], clock[1])
        torch.testing.assert_close(connected(*args, "continuous"), clock)
        torch.testing.assert_close(connected(*args, "binary")[1], result[0])

    def test_teacher_changes_only_fitting_and_shares_neighbours(self):
        import torch
        from inference.models.reading_joins import HOP, connected
        clock = torch.full((2, 3), 10.)*HOP
        raw = torch.zeros(2, 9)
        raw[:, 5] = -5
        raw[:, 3] = 1.
        raw.requires_grad_()
        args = raw, clock, torch.ones(2, 2), torch.tensor([False, True]), "acoustic"
        truth = torch.tensor([True, False])
        result = connected(*args, teacher=truth)
        self.assertEqual(result[0, 2], result[1, 0])
        self.assertEqual(result[0, 1], 0)
        result.sum().backward()
        self.assertGreater(raw.grad[0, 3], 0)
        self.assertEqual(raw.grad[0, 1], 0)
        torch.testing.assert_close(connected(*args), clock)

    def test_auxiliary_outputs_do_not_change_playback(self):
        import torch
        from inference.models.reading_joins import connected
        raw = torch.randn(4, 9)
        args = torch.full((4, 3), 120.), torch.ones(4, 2), torch.zeros(4, dtype=torch.bool), "acoustic"
        expected = connected(raw, *args)
        raw[:, 6:] = float("nan")
        torch.testing.assert_close(connected(raw, *args), expected)

    def test_meat_differs_from_me_and_respects_overrides(self):
        from inference.cli import pronounce
        lex = {"me": ("m", "iː"), "meat": ("m", "iː"), "meet": ("m", "iː", "t")}
        vocab = {"#": 1, "m": 2, "iː": 3, "t": 4}
        x, _ = pronounce("Me meat meet", lex, vocab, clauses=True)
        self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 2, 3, 4, 2, 3, 4, 1])
        for kwargs in (dict(variants=lex), dict(roles=None, forms=lambda *_: {0: lex["meat"]})):
            x, _ = pronounce("Meat", lex, vocab, clauses=True, **kwargs)
            self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 1])
