# SPDX-License-Identifier: GPL-3.0-only
"""Trajectory selection, density and reader contracts."""

from importlib.util import find_spec
import math
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TrajectoryTests(unittest.TestCase):
    def test_one_component_matches_normal_and_ignores_missing_halves(self):
        import torch
        from experiments.neural.mixture_trials import likelihood
        y = torch.tensor([[[1., 100.]]])
        valid = torch.tensor([[[True, False]]])
        z = torch.zeros_like(y[:, None])
        nll = likelihood(y, valid, z, z+1, torch.zeros(1, 1))
        self.assertAlmostEqual(nll.item(), .5+.5*math.log(2*math.pi), places=6)

    def test_components_cannot_switch_between_words(self):
        import torch
        from experiments.neural.mixture_trials import likelihood
        y = torch.tensor([[[-1.], [1.]]])
        mu = torch.tensor([[[[-1.], [-1.]], [[1.], [1.]]]])
        sigma = torch.ones_like(mu)
        nll = likelihood(y, y.bool(), mu, sigma, torch.zeros(1, 2))
        self.assertAlmostEqual(nll.item(), 1+.5*math.log(2*math.pi), places=6)

    def test_prior_choice_is_shared_within_sentence(self):
        import torch
        from inference.models.reading_mixture import choose
        means = torch.arange(16.).reshape(2, 2, 2, 2)
        p = torch.tensor([[.25, .75], [.5, .5]])
        torch.testing.assert_close(choose(means, p.log(), "top"), means[[0, 1], [1, 0]])
        torch.testing.assert_close(choose(means, p.log(), "second"), means[[0, 1], [0, 1]])
        torch.testing.assert_close(choose(means, p.log(), "mean"), (means*p[..., None, None]).sum(1))

    def test_playback_masks_padding_and_preserves_duration(self):
        import torch
        from inference.models.reading_prominence import WIDTH, sentence_model
        config = dict(width=16, depth=1, components=3, choice="mean")
        model = sentence_model(config).eval()
        x = torch.randn(1, 4, WIDTH+773)
        valid = torch.tensor([[True, True, False, False]])
        with torch.no_grad():
            out = model(x, valid)
            x[:, 2:] = 100
            torch.testing.assert_close(out, model(x, valid))
        self.assertEqual(out.shape, (1, 4, 3))
        self.assertFalse(out[..., 0].any())
        self.assertFalse(out[:, 2:].any())
        self.assertTrue((out.abs() <= 1).all())

    def test_masked_gradient_is_finite(self):
        import torch
        from experiments.neural.mixture_trials import loss
        from inference.models.reading_mixture import Trajectories
        from inference.models.reading_prominence import WIDTH
        net = Trajectories(16, 1, 3)
        rows = torch.zeros(2, 4, 10)
        rows[0, :, 3:5] = rows[0, :, 8:10] = 2
        outputs = net(torch.randn(2, 4, WIDTH+773), torch.ones(2, 4, dtype=torch.bool))
        value, stats = loss(rows, outputs, 1.6)
        value.backward()
        self.assertTrue(torch.isfinite(stats).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
