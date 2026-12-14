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

    def test_answered_uses_known_stem_only_in_unforced_reading(self):
        original = ("a", "n", "s", "ɜː", "d")
        stem = ("ɑː", "n", "s", "ə")
        lex = {"answer": stem, "answered": original}
        labels = "# a n s ɜː d ɑː ə".split()
        vocab = {p: i for i, p in enumerate(labels, 1)}

        def reading(entries, clauses=True, **kwargs):
            features, _ = pronounce("Answered.", entries, vocab, clauses, **kwargs)
            return tuple(labels[int(i)-1] for i in features[1:-1, 2])

        self.assertEqual(reading(lex), (*stem, "d"))
        self.assertEqual(lex["answered"], original)
        self.assertEqual(reading(lex, False), original)
        self.assertEqual(reading({"answered": original}), original)
        self.assertEqual(reading(lex, variants={"answered": original}), original)
        self.assertEqual(reading(lex, forms=lambda tokens, source: {0: original}), original)
        del vocab["ɑː"]
        self.assertEqual(reading(lex), original)
