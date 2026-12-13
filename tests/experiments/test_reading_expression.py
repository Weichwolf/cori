# SPDX-License-Identifier: GPL-3.0-only
"""Sentence scope, curve interpolation and padding in the expression trials."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class ExpressionTests(unittest.TestCase):
    def test_reported(self):
        from inference.models.reading_expression import spans
        text = 'He turned. “Did you,” he said, “really think so?” I waited.'
        (ids, words, mark, dialogue), = spans(text)
        self.assertEqual(ids.tolist(), [2, 3, 6, 7, 8])
        self.assertEqual(words, "did you really think so".split())
        self.assertEqual(mark, "?")
        self.assertTrue(dialogue)

    def test_stream_quote(self):
        from inference.models.reading_expression import spans
        rows = list(spans('Wait!” he said. Was it too late?', True))
        self.assertTrue(rows[0][-1])
        self.assertFalse(rows[1][-1])
        self.assertEqual(rows[1][0].tolist(), [3, 4, 5, 6])
        self.assertFalse(list(spans("It was late.")))

    def test_curve(self):
        import torch
        from inference.models.reading_expression import Expression, inputs, KNOTS
        x = inputs("who was there".split(), "?", True)
        weights = x[:, -2*KNOTS:].reshape(-1, KNOTS)
        torch.testing.assert_close(weights.sum(1), torch.ones(6))
        for local in (True, False):
            model = Expression(8, local)
            self.assertFalse(model(x).any())
            with torch.no_grad():
                model.net[-1].bias.fill_(.25)
            torch.testing.assert_close(model(x), model(x.unsqueeze(0))[0])
            self.assertLess(float(model(x).detach().abs().max()), 1.74)

    def test_masked_errors(self):
        import torch
        from experiments.neural.expression_trials import errors
        batch = torch.tensor([[[0., 0., 1., 2., 1., 1.], [1., 2., 4., 6., 0., 0.]]])
        delta = torch.zeros(1, 2, 2, requires_grad=True)
        pitch, spread = errors(batch, delta, True)
        (pitch+spread).backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertFalse(delta.grad[:, 1].any())
