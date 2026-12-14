# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from experiments.evaluation.opening_pauses import openings
from inference.frontend.clauses import clauses
from inference.models.reading_gaps import BINS, boundaries, median
from inference.models.reading_opening_pauses import adjust, corrected, cues, network


class OpeningPausesTest(unittest.TestCase):
    def test_changes_only_first_short_comma(self):
        text = "Well, when you arrive, call me. After the last train left, we walked. Yes, indeed."
        parts = list(clauses(text, complete=True))
        expected = [word for words, mark in parts for word in words]
        self.assertEqual(openings(text, expected), [(1, "well"), (14, "yes")])
        rows = list(boundaries(text))
        prob = torch.zeros(len(rows), BINS)
        prob[:, 4] = 1.
        size = BINS+len(cues(["yes"], [False, False], []))
        model = network(size, 4)
        with torch.no_grad():
            model[-1].bias.fill_(1.)
        config = dict(width=4, vocabulary=[], states=[model.state_dict()], context=False)
        pred = adjust(text, parts, rows, torch.zeros(len(rows), 1), prob, config)
        self.assertEqual(torch.where(pred != median(prob))[0].tolist(), [0, 5])

    def test_no_negative_pause_and_bounded_extension(self):
        out = corrected(torch.tensor([10., 10.]), torch.tensor([-100., 100.]))
        torch.testing.assert_close(out, torch.tensor([0., 190.]))

    def test_quote_switch(self):
        self.assertEqual(cues(["yes"], [True, False], ["yes"])[4:], [True, False, True, True])

    def test_recovered_quote_edges_follow_clause_offsets(self):
        from unittest.mock import patch
        import numpy as np
        from experiments.neural.opening_pauses import quote_edges

        group = [(0, 10, 3, 5, ["oh"], ","), (10, 30, 5, 10, ["she", "said"], ","),
                 (30, 50, 10, 15, ["yes"], ".")]
        records = [("01-0001", group, "", np.array([True, False, False, True]))]
        with patch("experiments.neural.paragraph_playback.records", return_value=records):
            self.assertEqual(quote_edges(None), {("01-0001", 3): [True, False],
                                                 ("01-0001", 5): [False, True]})
