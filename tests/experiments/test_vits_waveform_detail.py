# SPDX-License-Identifier: GPL-3.0-only

import math
import unittest

import torch

from experiments.neural.vits_waveform_detail import HOP, detail_errors, waveform_features


class WaveformDetailTest(unittest.TestCase):
    def test_periodicity_generalizes_across_pitch_and_level(self):
        time = torch.arange(16*HOP)
        tone = torch.sin(2*math.pi*time/113)
        lower = .2*torch.sin(2*math.pi*time/173)
        noise = torch.randn(len(time), generator=torch.Generator().manual_seed(5))
        features = waveform_features(torch.stack((tone, lower, noise)))
        self.assertEqual(features.shape, (3, 16, 3))
        self.assertTrue((features[:2, 2:-2, 0] > 3).all())
        self.assertTrue((features[2, 2:-2, 0] < 0).all())

    def test_loss_excludes_padding_and_penalizes_impulses(self):
        clean = torch.zeros(3*HOP)
        target = [{"waveform_detail": waveform_features(clean)}]
        broken = clean[None].clone()
        broken[0, HOP+30] = .75
        broken.requires_grad_()
        quiet, isolated = detail_errors(broken, torch.tensor([[True, False, True]]), rows=target)
        self.assertEqual((quiet.item(), isolated.item()), (0., 0.))
        quiet, isolated = detail_errors(broken, torch.ones((1, 3), dtype=torch.bool), rows=target)
        self.assertEqual(quiet.item(), 0.)
        self.assertGreater(isolated.item(), .5)
        (quiet+isolated).backward()
        self.assertTrue(torch.isfinite(broken.grad).all())
