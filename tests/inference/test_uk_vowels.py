# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for live British IPA in the neural reader."""

import unittest
from unittest.mock import patch

import numpy as np

from inference.cli import pronounce


class UkVowelTest(unittest.TestCase):
    @patch("inference.frontend.lexicon.shutil.which", return_value="espeak-ng")
    @patch("inference.frontend.lexicon.subprocess.run")
    def test_combined_and_separate_ipa_match_dictionary_features(self, run, which):
        vocab = {p: i for i, p in enumerate("# ɛ k s p aj ə z a ɪ".split(), 1)}
        expected = {"expires": ("ɛ", "k", "s", "p", "aj", "ə", "z")}
        for clauses in (True, False):
            target, pauses = pronounce("Expires.", expected, vocab, clauses)
            for ipa in ("ˈaɪə", "ˈaɪ_ə"):
                run.return_value.stdout = f"ɛ_k_s_p_{ipa}_z\n"
                actual, gaps = pronounce("Expires.", {}, vocab, clauses)
                np.testing.assert_array_equal(actual, target)
                self.assertEqual(gaps, pauses)
        self.assertEqual(run.call_count, 4)
