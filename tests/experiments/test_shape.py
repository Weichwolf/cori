# SPDX-License-Identifier: GPL-3.0-only
"""Check the fixed clock and separation of pitch motion and register."""

from importlib.util import find_spec
import unittest

import numpy as np


class PeakTests(unittest.TestCase):
    def test_same_support_and_boundaries(self):
        from experiments.neural.shape_metrics import evaluate
        ref = [[0., 120.], [220., 220.], [50., 50.], [900., 900.]]
        alt = [[200., 0.], [80., 80.], [10., 10.], [100., 100.]]
        rows = evaluate(np.array([ref, alt]), np.ones((4, 2), bool), [3, 1])
        self.assertEqual(rows[0]["peak"], [0.])
        self.assertEqual(rows[0]["rise"], [0.5])
        self.assertEqual(rows[0]["fall"], [1.])
        self.assertNotIn("motion", evaluate(np.array([ref, alt]),
                         np.array([[True, False]]*4), [4])[0])
        self.assertNotIn("rise", rows[1])
        self.assertEqual(rows[1]["centred"], [0.])

    def test_near_tied_peaks(self):
        from experiments.neural.shape_metrics import evaluate
        ref = [[0., 0.], [50., 50.], [99., 99.]]
        row = evaluate(np.array([ref, ref]), np.ones((3, 2), bool), [3])[0]
        self.assertNotIn("peak", row)


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class ShapeTests(unittest.TestCase):
    def test_centre_uses_supported_halves_per_clause(self):
        import torch
        from inference.models.reading_shape import centre, membership
        starts = torch.tensor([[True, False, True, False]])
        valid = torch.tensor([[True, True, True, False]])
        same = membership(starts, valid)
        pitch = torch.tensor([[[1., 2.], [3., 9.], [-5., -5.], [20., 20.]]])
        supported = valid[..., None].expand_as(pitch).clone()
        supported[0, 1, 1] = False
        result = centre(pitch, same, supported)
        torch.testing.assert_close(result[supported], torch.tensor([-1., 0., 1., 0., 0.]))

    def test_slope_integral_resets_and_keeps_clock(self):
        import torch
        from inference.models.reading_shape import WIDTH
        from inference.models.reading_prominence import sentence_model
        net = sentence_model(dict(width=8, depth=0, shape="slope", choice="mean")).eval()
        x = torch.zeros(1, 4, WIDTH+773)
        x[..., -2:] = 1
        x[:, [0, 2], WIDTH-5] = 1
        valid = torch.tensor([[True, True, True, False]])
        with torch.no_grad():
            net.head[-1].bias[1:3] = .2
            scores = net(x, valid)
        self.assertFalse(scores[..., 0].any())
        torch.testing.assert_close(scores[0, :, 1:], torch.tensor(
            [[-.3, -.1], [.1, .3], [-.1, .1], [0., 0.]]))

    def test_loss_never_crosses_a_clause_break(self):
        import torch
        from experiments.neural.shape_trials import motion_loss
        rows = torch.full((1, 2, 11), 3.)
        rows[0, 1, 6:8] = 4
        loss = motion_loss(rows, torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
        torch.testing.assert_close(loss, torch.tensor([.5, 0., 0.]))

    def test_unvoiced_coordinates_cannot_select_a_code(self):
        import torch
        from experiments.neural.shape_book import nearest
        weights = torch.tensor([[1., 0.]])
        book = torch.tensor([[0., 0.], [1., 10.]])
        self.assertEqual(nearest(torch.tensor([[0., 10.]]), weights, book).item(), 0)
