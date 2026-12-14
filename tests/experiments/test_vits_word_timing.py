# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.neural.spectral_clock import digest
from experiments.neural.vits_word_timing import recorded_groups, verify_alignment_parent, word_groups
from inference.models.vocoder import RATE, STEP


class VitsWordTimingTest(unittest.TestCase):
    def test_spaces_and_punctuation_stay_in_the_gaps(self):
        symbols = list("^_m_a_,_ _k_ˈ_a_ː_._$")
        groups, spoken = word_groups(symbols)
        self.assertEqual(spoken, ["ma", "ka"])
        self.assertEqual(groups.tolist(), [0, 0, 1, 1, 1, 2, 2, 2, 2, 2,
                                           3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4])

    def test_reference_gaps_use_the_original_frame_boundaries(self):
        data = {
            "labels": np.array(["#", "m", "a", "#", "k", "a", "#"]),
            "onset": np.array([0, 1, 0, 0, 1, 0, 0]),
            "idx": np.array([0, 1, 1, 2, 3, 3, 4, 4, 5, 6]),
        }
        result = recorded_groups(data, 0, 10, 1, 6, 2)
        torch.testing.assert_close(result, torch.tensor([1, 3, 2, 3, 1])*RATE/(100*STEP))

    def test_frozen_hidden_states_survive_prior_fitting_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, candidate = root/"original.pt", root/"candidate.pt"
            mean, clock = "model_g.enc_p.proj.bias", "model_g.dp.test_weight"
            torch.save(dict(state_dict={mean: torch.tensor([.1]), clock: torch.tensor([1.])}), original)
            torch.save(dict(state_dict={mean: torch.tensor([.2]), clock: torch.tensor([1.])}), candidate)
            verify_alignment_parent(candidate, original, digest(original))
            torch.save(dict(state_dict={mean: torch.tensor([.2]), clock: torch.tensor([2.])}), candidate)
            with self.assertRaisesRegex(ValueError, "clock"):
                verify_alignment_parent(candidate, original, digest(original))
