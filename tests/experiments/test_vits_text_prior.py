# SPDX-License-Identifier: GPL-3.0-only

import unittest

import torch

from experiments.neural.vits_text_prior import resample_targets


class ResampleTargetsTest(unittest.TestCase):
    def test_equal_clocks_keep_the_spectrum(self):
        values = torch.arange(14.).reshape(2, 7)
        counts = torch.tensor([2, 3, 2])
        torch.testing.assert_close(resample_targets(values, counts, counts), values, rtol=0, atol=0)

    def test_stretch_and_compression_stay_within_each_token(self):
        values = torch.tensor([[0., 1., 10., 11., 12., 20., 21.]])
        old = torch.tensor([2, 3, 2])
        new = torch.tensor([3, 1, 2])
        expected = torch.tensor([[0., .5, 1., 11., 20., 21.]])
        torch.testing.assert_close(resample_targets(values, old, new), expected)
