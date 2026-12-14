# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from inference.models.reading_excitation import Excitation, excitation_noise
from inference.models.vocoder import STEP
from inference.playback.reading_stream import blocks


class ExcitationTest(unittest.TestCase):
    def test_noise_is_reproducible_and_private_to_the_window(self):
        before = torch.random.get_rng_state()
        a = excitation_noise("Quiet.", (1, 20), "cpu")
        self.assertTrue(torch.equal(a, excitation_noise("Quiet.", (1, 20), "cpu")))
        self.assertFalse(torch.equal(a, excitation_noise("Other.", (1, 20), "cpu")))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_silent_bins_and_identity(self):
        hidden = torch.randn(1, 8, 512)
        noise = excitation_noise("Read.", (1, 8), "cpu")
        spec = torch.randn_like(noise)
        self.assertTrue(torch.equal(Excitation(48, "gain")(hidden, spec, noise), spec))
        for mode in ("joint", "noise"):
            model = Excitation(48, mode)
            self.assertFalse(model(hidden, spec*0, noise).any())
            self.assertTrue(torch.equal(model(hidden, spec, noise)[..., -1], spec[..., -1]))
            with self.assertRaises(ValueError):
                model(hidden, spec, noise[:, 1:])

    def test_overlap_uses_global_noise_positions(self):
        class Decoder:
            context = 5

            def decode_at(self, mel, start):
                return noise[:, start:start+mel.shape[1], 0].real.repeat_interleave(STEP, dim=1)

        noise = excitation_noise("Hello.", (1, 70), "cpu")
        x = torch.randn(1, 70, 80)
        decoder = Decoder()
        actual = torch.cat(list(blocks(x, decoder, size=13)))
        self.assertTrue(torch.equal(actual, decoder.decode_at(x, 0)[0]))
