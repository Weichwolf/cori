# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import torch

from inference.models.reading_prominence import WIDTH, summarize
from inference.models.reading_word_accent import WordAccent, contour_shift


class WordAccentContourTests(unittest.TestCase):
    def test_contour_keeps_word_level_and_needs_both_voiced_halves(self):
        x = torch.zeros((1, 2, WIDTH+1+768+4))
        x[..., -2:] = torch.tensor([[1., 1.], [1., 0.]])
        valid = torch.ones((1, 2), dtype=torch.bool)
        model = WordAccent(contour=True).eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(x, valid), torch.zeros((1, 2, 2)))
            model.head[-1].bias[1] = 1.
            output = model(x, valid)
            self.assertLess(output[0, 0, 0].item(), 0)
            self.assertGreater(output[0, 0, 1].item(), 0)
            torch.testing.assert_close(output.mean(-1), torch.zeros((1, 2)))
            torch.testing.assert_close(output[0, 1], torch.zeros(2))

    def test_interpolation_follows_voiced_phase_and_leaves_pauses_clear(self):
        words = np.array([-1, 0, 0, 0, 0, 0, 1, 1, 1])
        speech = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
        voiced = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=bool)
        shifts = contour_shift(np.array([[-1., 1.], [.5, .5]]), words, speech, voiced)
        self.assertEqual(shifts[1], -1.)
        self.assertEqual(shifts[4], 1.)
        np.testing.assert_array_equal(shifts[[0, 5]], 0.)
        np.testing.assert_array_equal(shifts[6:], .5)
        summary = summarize(words, speech, np.arange(len(words)), voiced, 1.)
        np.testing.assert_array_equal(summary[:, 3:], [[2, 1], [1, 0]])
