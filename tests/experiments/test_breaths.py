# SPDX-License-Identifier: GPL-3.0-only
"""Multi-pause inference, boundary supervision and verb form repairs."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class BreathTests(unittest.TestCase):
    def test_padding(self):
        import torch
        from inference.models.reading_breaths import Breath
        from training.fit.breath_trials import loss
        net = Breath(7, 16, 3).eval()
        x = torch.randn(2, 10, 7)
        valid = torch.arange(10) < torch.tensor([[10], [5]])
        out = net(x, valid)
        torch.testing.assert_close(out[1, :5], net(x[1:, :5], valid[1:, :5])[0])
        self.assertFalse(out[~valid].any())
        y = torch.zeros(2, 10, 3)
        y[:, 2, 0] = 200
        a = loss(out, y, valid, True)
        y[~valid] = 500
        torch.testing.assert_close(a, loss(out, y, valid, True))

    def test_neighbors(self):
        import torch
        from training.fit.breath_trials import neighbors
        gaps = torch.tensor([[0, 0, 120, 0, 0, 0, 0, 0, 200]])
        result = neighbors(gaps, torch.arange(9)[None] < 8)[0]
        self.assertEqual(result[:, 0].tolist(), [0, 0, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(result[:, 1].tolist(), [1, 1, 0, 0, 0, 0, 0, 0, 0])

    def test_peaks(self):
        import torch
        from inference.models.reading_breaths import select
        scores = torch.zeros(12, 7)
        scores[[0, 3, 7, 8], :] = torch.tensor([[.5], [.9], [.6], [.5]])
        self.assertEqual(select(scores), {3: 500, 8: 500})
        self.assertFalse(select(scores, .95))

    def test_clause_offsets(self):
        import torch
        from inference.models.reading_boundaries import predict, LEVELS
        bundle = dict(semantic=True, threshold=.5, spacing=5, levels=LEVELS)
        scores = torch.zeros(7, 7)
        scores[[0, 5, 6]] = .9
        with patch('inference.models.reading_semantics.score', return_value=scores):
            text = "Yes. A very long road to the old railway station, with a small shop."
            self.assertEqual(predict(text, bundle), {3: .5, 8: .5, 12: .5})

    def test_verb_forms(self):
        from training.fit.breath_trials import verb_forms
        rows = dict(spy=("s", "p", "aj"), spied=("s", "p", "iː", "d"),
                    apply=("a", "p", "ə", "l", "i"), applied=("ə", "p", "l", "aj", "d"),
                    overly=("əw", "v", "ə", "l", "i"), deny=("d", "ɪ", "n", "aj"))
        self.assertEqual(verb_forms(rows), dict(spied=("s", "p", "aj", "d"), apply=rows["applied"][:-1]))
        self.assertFalse(verb_forms(rows | verb_forms(rows)))

    def test_spacing(self):
        import torch
        from inference.models.reading_breaths import select
        scores = torch.zeros(16, 7)
        scores[[1, 6, 14]] = torch.tensor([[.8], [.7], [.9]])
        self.assertEqual(set(select(scores, spacing=6)), {1, 14})
        self.assertEqual(set(select(scores, spacing=5)), {1, 6, 14})
