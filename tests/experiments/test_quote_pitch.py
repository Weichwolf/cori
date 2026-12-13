# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from inference.models.reading_quote_pitch import anchors, layout, turn_shift


class QuotePitchTest(unittest.TestCase):
    def test_prefers_preceding_narrator(self):
        text = 'He went to the door. “Keep out.” Nobody moved.'
        self.assertEqual(list(anchors(layout(text))), [(1, 0)])

    def test_does_not_cross_paragraphs(self):
        text = '“Please wait.”\n\nShe picked up the bag.'
        self.assertEqual(list(anchors(layout(text))), [])

    def test_lowers_quote_when_target_is_below_narration(self):
        quote = np.linspace(0., 1., 20)
        anchor = np.zeros(18)
        result = turn_shift(quote, anchor, np.ones(20, bool), -.2, .15, .65)
        self.assertLess(np.median(result), 0)
        self.assertGreaterEqual(result.min(), -1.2)

    def test_no_pitch_without_an_anchor(self):
        quote = np.linspace(0., 1., 20)
        result = turn_shift(quote, np.zeros(2), np.ones(20, bool), -.2, .8, .65)
        np.testing.assert_array_equal(result, np.zeros(len(quote)))
