# SPDX-License-Identifier: GPL-3.0-only
"""Check dynamics on synthetic inputs without using the corpus."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestDynamics(unittest.TestCase):
    def test_stress_and_clocks_ignore_pitch_insert(self):
        import torch
        from inference.models.reading_dynamics import Dynamics, WIDTH, STRESS_WIDTH
        rows = torch.randn(2, 10, 12+WIDTH+STRESS_WIDTH)
        expanded = torch.cat((rows[..., :-2], torch.randn(2, 10, 1), rows[..., -2:]), -1)
        mel = torch.zeros(2, 10, 80)
        model = Dynamics(True)
        with torch.no_grad():
            model.net[-1].weight.normal_()
        torch.testing.assert_close(model(mel, rows), model(mel, expanded))
        with self.assertRaises(ValueError):
            model(mel, rows[..., :-2])

    def test_identity_bounds_and_interpolation(self):
        import torch
        from inference.models.reading_dynamics import Dynamics
        mel = torch.zeros(1, 2, 80)
        mel[:, 1] = -7
        model = Dynamics(False)
        self.assertTrue(torch.equal(model(mel, None), mel))
        with torch.no_grad():
            model.net[-1].bias.copy_(torch.linspace(-10, 10, 8))
        result = model(mel, None)
        self.assertTrue(torch.equal(result[:, 1], mel[:, 1]))
        self.assertTrue((result[:, 0].diff() >= -1e-6).all())
        self.assertLessEqual(float((result-mel).detach().abs().max()), .80001)

    def test_vowel_motion_masks_and_gradients(self):
        import torch
        from experiments.neural.dynamics_trials import contour
        valid = torch.ones(1, 16, dtype=torch.bool)
        target = torch.zeros(1, 16, 80)
        output = target+.5
        self.assertAlmostEqual(contour(output, target, valid, valid).item(), 0.)
        output[:, 5] += 1.
        output.requires_grad_()
        self.assertFalse(contour(output, target, valid, ~valid).any())
        score = contour(output, target, valid, valid)
        score.backward()
        self.assertTrue(output.grad[:, 5].any())
        valid[:, 5] = False
        self.assertFalse(contour(output, target, valid, valid).any())
