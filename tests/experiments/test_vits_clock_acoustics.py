# SPDX-License-Identifier: GPL-3.0-only

import unittest

import torch

from experiments.neural.vits_clock_acoustics import verify_shared_acoustics


class SharedAcousticsTest(unittest.TestCase):
    def setUp(self):
        self.prior = "model_g.enc_p.proj.bias"
        self.decoder = "model_g.dec.conv_post.weight"
        self.old = {self.prior: torch.tensor([.1, .2, .3, .4]),
                    self.decoder: torch.tensor([1.]),
                    "model_g.dp.original": torch.tensor([2.])}
        self.new = {self.prior: torch.tensor([.5, .6, .3, .4]),
                    self.decoder: torch.tensor([1.]),
                    "model_g.dp.replacement": torch.tensor([3.])}

    def test_cache_supports_a_new_prior_mean_and_duration_predictor(self):
        verify_shared_acoustics(self.old, self.new)

    def test_cache_rejects_a_changed_prior_scale(self):
        self.new[self.prior][-1] = .9
        with self.assertRaisesRegex(ValueError, "proj"):
            verify_shared_acoustics(self.old, self.new)

    def test_cache_rejects_a_changed_decoder(self):
        self.new[self.decoder] = torch.tensor([0.])
        with self.assertRaisesRegex(ValueError, "conv_post"):
            verify_shared_acoustics(self.old, self.new)
