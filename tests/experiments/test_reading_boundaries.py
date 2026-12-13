# SPDX-License-Identifier: GPL-3.0-only
"""Text-only internal gap inference and calibration tests."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestBoundaries(unittest.TestCase):
    def test_ordered(self):
        import torch
        from inference.models.reading_boundaries import logits
        x = torch.zeros(1, 8, requires_grad=True)
        p = logits(torch.nn.Identity(), x, True).sigmoid()
        torch.testing.assert_close(p[0], torch.arange(7, 0, -1)/8)
        p.sum().backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_median(self):
        from inference.models.reading_boundaries import duration
        self.assertEqual(duration([1.]*7), 500)
        self.assertEqual(duration([1., .5, 0., 0., 0., 0., 0.]), 80)
        self.assertAlmostEqual(duration([.9, .8, .6, .4, .2, .1, 0.]), 150)

    def test_offset(self):
        import numpy as np
        import torch
        import inference.models.reading_boundaries as rb
        text = "Well, one two three four five, six seven eight nine."
        scores = torch.tensor([[.9, .8, p, .4, .2, .1, 0.] for p in (.51, .6, .3)])
        def docs(rows):
            return ((None, row) for row in rows)
        def vectors(doc, words, mark, previous):
            return np.zeros((len(words)-3, 475))
        with patch.object(rb, "parse", docs), patch.object(rb, "features", vectors), \
                patch.object(rb, "probabilities", return_value=scores):
            result = rb.predict(text, dict(levels=rb.LEVELS))
        self.assertEqual(list(result), [4])
        self.assertAlmostEqual(result[4], .15)
