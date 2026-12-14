# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from experiments.neural.vocos_long import batches
from inference.models.reading_joint import JointAcoustics
from inference.models.reading_net import Reading


class JointTest(unittest.TestCase):
    def test_exact_coverage(self):
        units = [(n*100, n) for n in range(1, 80)]
        plan = batches(units, 50, 17)
        self.assertEqual(plan, batches(units, 50, 17))
        self.assertEqual(units, sorted(unit for batch in plan for unit in batch))
        for batch in plan:
            if len(batch) > 1:
                self.assertLessEqual(len(batch)*max(n for _, n in batch), 50)

    def test_controls_and_fixed_duration(self):
        model = Reading(20, 32, pitch_bins=True).eval()
        x = torch.zeros(2, 18, 12+model.features)
        valid = torch.arange(18)[None] < torch.tensor([14, 18])[:, None]
        baseline = model(x, valid)
        model.joint_acoustics = JointAcoustics(32, 48).eval()
        for before, after in zip(baseline, model(x, valid), strict=True):
            self.assertTrue(torch.equal(before, after))
        with torch.no_grad():
            model.joint_acoustics.controls[-1].bias.fill_(.1)
            model.joint_acoustics.output[-1].bias.fill_(.1)
        mel, duration, pitch, voice, energy = model(x, valid)
        self.assertTrue(torch.equal(duration, baseline[1]))
        self.assertFalse(torch.equal(mel, baseline[0]))
        for i, value in enumerate((pitch, voice, energy), 2):
            self.assertFalse(torch.equal(value, baseline[i]))
        p, v = model(x, valid, pitch_only=True)
        self.assertTrue(torch.equal(pitch, p))
        self.assertTrue(torch.equal(voice, v))

    def test_intervals_never_cross_an_unvoiced_frame(self):
        from experiments.neural.vocos_long import contour_terms

        pitch = torch.tensor([[1., 1., 1., 0., 2., 2., 2.]])
        voiced = pitch > 0
        target = torch.zeros_like(pitch)
        interval, spread = contour_terms(pitch, target, voiced)
        self.assertEqual(interval.item(), 0.)
        self.assertGreater(spread.item(), 0.)
        pitch[0, 1] += .25
        self.assertGreater(contour_terms(pitch, target, voiced)[0].item(), 0.)
