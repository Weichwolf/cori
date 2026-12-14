# SPDX-License-Identifier: GPL-3.0-only

import unittest

import torch

from experiments.neural.dialogue_range import CENTS, errors, summary


class DialogueRangeTest(unittest.TestCase):
    def test_translation_preserves_span_and_padding(self):
        pitch = torch.tensor([[0., .5, 0.]])
        target = torch.tensor([[.25, .75, 0.]])
        valid = torch.tensor([[True, True, False]])
        measured = errors(torch.tensor([1.25]), torch.tensor([[.4, .4]]), valid,
                          pitch, target, valid, register=True)
        torch.testing.assert_close(measured, torch.zeros_like(measured))

    def test_range_can_match_with_reversed_pitch(self):
        pitch = torch.tensor([[-1., 1.]])
        target = torch.tensor([[1.5, -1.5]])
        valid = torch.ones_like(pitch, dtype=torch.bool)
        spans = torch.stack([summary(pitch), summary(target)])[None]
        measured = errors(torch.tensor([1.5]), spans, valid, pitch, target, valid)
        torch.testing.assert_close(measured/CENTS, torch.tensor([[0., 3., 3.]]))
