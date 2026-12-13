# SPDX-License-Identifier: GPL-3.0-only
"""Word and clause timing contracts."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class PaceTests(unittest.TestCase):
    def test_stressed_duration(self):
        from inference.models.reading_pace import WIDTH, STRESS_WIDTH, features
        phones = np.zeros((4, 10+WIDTH+STRESS_WIDTH))
        phones[[0, 3], 7] = 1
        phones[1, [10+WIDTH+3, 10+WIDTH+8]] = 1
        x, length, n = features(phones, np.array([2, 6, 4, 3]))
        np.testing.assert_array_equal(length, [12, 3])
        np.testing.assert_array_equal(n, [3, 1])
        np.testing.assert_allclose(x[0, -2:], [.5, .5])
        with self.assertRaises(ValueError):
            features(phones[1:], np.ones(3)*5)

    def test_local_offsets_preserve_total_before_clipping(self):
        import torch
        from inference.models.reading_pace import Pace, WIDTH
        net = Pace("phrase").eval()
        with torch.no_grad():
            net.out.weight[0].normal_(std=.025)
            net.out.bias[1] = .25
            x = torch.randn(1, 4, WIDTH+11)
            frames = torch.tensor([[13., 20., 7., 59.]])
            valid = torch.tensor([[True, True, True, False]])
            shift = net(x, valid, frames)
            target = 40*(.15*torch.tensor(.25).tanh()).exp()
            torch.testing.assert_close((frames*valid*shift.exp()).sum(), target)
            torch.testing.assert_close(shift[:, :3], net(x[:, :3], valid[:, :3], frames[:, :3]))
            self.assertEqual(float(shift[0, 3]), 0.)

    def test_playback_clock(self):
        from inference.models.reading_pace import Pace, WIDTH, STRESS_WIDTH, adjust
        from inference.models.control_frames import expand
        from experiments.neural.pace_score import clock, STEP, RATE
        phones = np.zeros((7, 10+WIDTH+STRESS_WIDTH))
        phones[[1, 4], 7] = 1
        phones[[0, 3, 6], 2] = 1
        counts = np.array([4, 6, 10, 20, 9, 11, 8])
        net = Pace("phrase")
        net.out.bias.data[1] = 2
        config = dict(mode="phrase", states=[net.state_dict()])
        result = adjust("Enter, please.", phones, counts, 1, config)
        times, gaps = clock(expand(phones, result), 1)
        np.testing.assert_array_equal(gaps, [4, 20, 8])
        np.testing.assert_allclose(times, np.array([18, 23])*1000*STEP/RATE)

    def test_integer_training_forward(self):
        import torch
        from training.fit.pace_trials import rounded, objective
        from inference.models.reading_prominence import retime
        x = torch.tensor([[8., 20., 10.]])
        n = torch.tensor([[4, 2, 1]])
        shift = torch.tensor([[-.25, .2, .02]], requires_grad=True)
        expected = [retime(np.array(v), float(d)).sum() for v,d in
                    zip(([2]*4, [12, 8], [10]), shift.detach()[0])]
        self.assertEqual(rounded(x, n, shift).tolist(), [expected])
        loss = objective(x, n, x+1, n > 0, shift)
        loss.backward()
        self.assertTrue(shift.grad.isfinite().all())
        self.assertTrue(shift.grad.abs().sum() > 0)

    def test_lexical_control_ignores_duration_inputs(self):
        import torch
        from inference.models.reading_pace import Pace, WIDTH
        net = Pace("lexical").eval()
        with torch.no_grad():
            net.out.weight.normal_(std=.02)
            x = torch.randn(1, 3, WIDTH+11)
            valid = torch.ones(1, 3, dtype=torch.bool)
            frames = torch.full((1, 3), 20.)
            baseline = net(x, valid, frames)
            x[..., -8:] += 2
            torch.testing.assert_close(net(x, valid, frames*2), baseline)

    def test_padding_excluded_from_metrics_and_loss(self):
        import torch
        from training.fit.pace_trials import measure, objective
        x = torch.tensor([[8., 20., 12.]])
        n = torch.tensor([[2., 4., 3.]])
        valid = torch.tensor([[True, True, False]])
        shift = torch.tensor([[.02, -.03, .25]])
        args = (x, n, x+2, valid, shift)
        for fn in (measure, objective):
            torch.testing.assert_close(fn(*args), fn(*(v[:, :2] for v in args)))

    def test_exact_integer_budget(self):
        import torch
        from inference.models.reading_pace import budget
        from training.fit.pace_trials import match_total
        valid = torch.tensor([[True, True, True], [True, True, False]])
        frames = torch.tensor([[4., 8., 13.], [2., 4., 99.]])
        n = torch.tensor([[2, 2, 3], [1, 2, 1]])
        shift = torch.tensor([[-.3, .25, -.1], [.2, -.1, .2]])
        result = budget(frames, n, shift, valid)
        torch.testing.assert_close(result.sum(1), (frames*valid).sum(1))
        self.assertTrue((result >= 2*n*valid).all())
        self.assertEqual(result[1, 2], 0)
        scaled = match_total(frames, frames+3, valid)
        torch.testing.assert_close((scaled*valid).sum(1), (frames*valid).sum(1))
