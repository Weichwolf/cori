# SPDX-License-Identifier: GPL-3.0-only
"""Distribution, interval and multiscale log-pitch invariants."""

from importlib.util import find_spec
import math
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestContour(unittest.TestCase):
    def test_masked_transport(self):
        import torch
        from experiments.neural.phrase_tuning import distribution
        x = torch.tensor([[1., 2., 3.], [8., 5., 7.]], requires_grad=True)
        mask = torch.tensor([[True, False, True], [False]*3])
        y = torch.tensor([[3., 12., 1.], [4., 4., 4.]])
        self.assertEqual(distribution(x, y, mask), 0)
        loss = distribution(x, y+1, mask)
        self.assertEqual(loss, 2)
        loss.backward()
        torch.testing.assert_close(x.grad, -mask.float())

    def test_intervals(self):
        import torch
        from experiments.neural.phrase_tuning import dynamics
        x = torch.ones(2, 9)
        mask = x.bool()
        y = x*5
        self.assertEqual(dynamics(x, y, mask), 0)
        y[:, -1] += 3
        mask[0, 0] = False
        self.assertEqual(dynamics(x, y, mask), 3)

    def test_rates(self):
        import torch
        from inference.models.reading_melody import bands
        x = torch.linspace(-1, 2, 48).reshape(2, 24)
        w = torch.zeros_like(x)
        w[0, :15] = .8
        z = bands(x, w)
        self.assertTrue(z.isfinite().all())
        torch.testing.assert_close(z[0, :15].sum(-1), x[0, :15]-x[0, :15].mean())
        torch.testing.assert_close(z[:1, :15], bands(x[:1, :15], w[:1, :15]))

    def test_batch_separation(self):
        import torch
        from training.fit.contour_trials import features, errors
        hz = torch.tensor([194., 194., 388.])
        estimates = torch.tensor([[1., 1.], [2., 1.], [0., .5]])
        ids = torch.tensor([[0, 1, -1], [2, -1, -1]])
        gains = torch.zeros(4, 4, requires_grad=True)
        metrics = errors(features((hz, estimates), ids), gains)
        torch.testing.assert_close(metrics[0], torch.full((4,), 3+5*math.log(2)))
        torch.testing.assert_close(metrics[-1], torch.full((4,), 3.))
        metrics[0, 1].backward()
        self.assertTrue(gains.grad.isfinite().all())
        self.assertEqual(gains.grad[0].abs().sum(), 0)
