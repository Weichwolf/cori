# SPDX-License-Identifier: GPL-3.0-only

import math
import unittest

import torch

from experiments.neural.vits_waveform_detail import HOP, autocorrelation, waveform_features
from experiments.neural.vits_waveform_pitch import pitch_detail, pitch_distribution
from inference.models.vocoder import RATE


class WaveformPitchTest(unittest.TestCase):
    def test_prefers_fundamental_to_longer_repetitions(self):
        time = torch.arange(24*HOP)/RATE
        hz = torch.tensor([124., 180., 255., 329.])
        angle = 2*math.pi*hz[:, None]*time
        wave = .14*angle.sin()+.05*(2*angle).sin()
        score, pitch = pitch_distribution(autocorrelation(wave, minimum=0))
        cents = (pitch[score[:, 4:-4].argmax(-1)]-torch.log2(hz[:, None]/200))*1200
        self.assertLess(cents.abs().max().item(), 30)

    def test_pitch_cost_has_finite_gradients_and_detects_detuning(self):
        time = torch.arange(24*HOP)/RATE
        target = .15*(2*math.pi*215*time).sin()[None]
        detuned = (.15*(2*math.pi*189*time).sin()[None]).requires_grad_()
        log_f0 = torch.full((24,), math.log2(215/200))
        rows = [{"waveform_detail": waveform_features(target)[0],
                 "waveform_pitch": torch.stack((log_f0, torch.ones_like(log_f0)), dim=-1)}]
        valid = torch.ones((1, 24), dtype=torch.bool)
        correct = pitch_detail(target, valid, rows=rows)
        shifted = pitch_detail(detuned, valid, rows=rows)
        self.assertLess(correct[2].item(), shifted[2].item())
        torch.stack(shifted).sum().backward()
        self.assertTrue(torch.isfinite(detuned.grad).all())
