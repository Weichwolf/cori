# SPDX-License-Identifier: GPL-3.0-only
"""Confidence weights should affect fitting only."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("parselmouth"), "Optional neural training")
class Reliability(unittest.TestCase):
    def test_voicing_and_distance(self):
        import numpy as np
        from experiments.neural.pitch_reliability import agreement
        hz = np.array([200., 200., 200., 200.])
        other = np.array([[0., 100., 205., 220.], [200., 210., 0., 400.]])
        self.assertEqual(agreement(hz, other).tolist(), [[False, False, True, False],
                                                        [True, True, False, False]])

    def test_training_only(self):
        import torch
        from experiments.neural.reliable_trials import append_votes
        rows = torch.zeros(3, 10)
        votes = torch.zeros(3, 5)
        ids = torch.tensor([[0, 2, -1]])
        out = append_votes(rows, ids, votes)
        self.assertEqual(out[:, -1].tolist(), [0., 1., 0.])
        votes[0, 4] = 1
        with self.assertRaises(ValueError):
            append_votes(rows, ids, votes)

    def test_objective(self):
        import torch
        from experiments.neural.reliable_trials import weighted, objective
        rows = torch.ones(1, 5, 12)
        rows[:, :, 3:5] = rows[:, :, 8:10] = 3
        rows[:, 0, 6] = 2
        rows[:, -1] = 0
        scores = torch.zeros(1, 5, 3, requires_grad=True)
        base, metrics = objective(rows, scores, 1.6)
        for spread in (False, True):
            loss, _ = weighted(rows, scores, 1.6, spread=spread)
            torch.testing.assert_close(base, loss)
        rows[:, 0, 10] = 0
        loss, _ = weighted(rows, scores, 1.6, spread=True)
        self.assertLess(float(loss.detach()), float(base.detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(scores.grad[:, -1].abs().sum().item(), 0.)
        with torch.no_grad():
            _, diagnostics = weighted(rows, scores, 1.6, spread=True)
            torch.testing.assert_close(metrics, diagnostics)

    def test_balance_by_training_band(self):
        import torch
        from experiments.neural.reliable_trials import balance
        rows = torch.ones(4, 12)
        rows[:, 3:5] = rows[:, 8:10] = 2
        rows[:, 6:8] = torch.tensor([[0.], [0.], [2.], [2.]])
        rows[[0, 2, 3], 10:12] = 0
        out = balance(rows, torch.tensor([[0, 1, 2, -1]]))
        mass = (.1+.9*out[:, 10:12].square())*out[:, 12:14]
        torch.testing.assert_close(mass[:2].sum(0), torch.tensor([2., 2.]))
        torch.testing.assert_close(mass[2], torch.ones(2))
        torch.testing.assert_close(out[3, 12:14], torch.ones(2))
