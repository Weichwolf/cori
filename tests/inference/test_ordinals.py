# SPDX-License-Identifier: GPL-3.0-only
"""Spoken ordinals must not change the aligned inventory text."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from inference.cli import ORDINAL_STOPS, pronounce, stream_audio
from inference.frontend.ordinals import expand_ordinals
from inference.frontend.text import chunks


class OrdinalTest(TestCase):
    def test_suffixes_and_teen_exceptions(self):
        self.assertEqual(expand_ordinals("“1st, 2ND, 3rd, 5th, 8th, 9th, 11th, 12th, 13th!”"),
                         "“first, second, third, fifth, eighth, ninth, eleventh, twelfth, thirteenth!”")
        self.assertEqual(expand_ordinals("20th 21st 32nd 43rd 50th 90th"),
                         "twentieth twenty first thirty second forty third fiftieth ninetieth")

    def test_british_compounds(self):
        self.assertEqual(expand_ordinals("100th, 111th, 1,002nd, 12,300th."),
                         "one hundredth, one hundred and eleventh, one thousand and second, "
                         "twelve thousand three hundredth.")
        self.assertEqual(expand_ordinals("1000000th 2,000,000,001st"),
                         "one millionth two billion and first")

    def test_preserves_unrelated_input(self):
        text = "A23rd 21stB 11st 112nd 13rd 4.5th 10,22nd 123 12:15 2026 1234567890123rd"
        self.assertEqual(expand_ordinals(text), text)
        self.assertEqual(chunks("8th").split(), ["eight", "th"])

    def test_dentals_only_for_known_stop_forms(self):
        for word, phones in ORDINAL_STOPS.items():
            vocab = {p: i for i, p in enumerate(sorted({"#", "θ", *phones}), 1)}
            expected = pronounce(word, {word: (*phones[:-1], "θ")}, vocab, True)[0]
            np.testing.assert_array_equal(pronounce(word, {word: phones}, vocab, True)[0], expected)
            custom = {word: ("θ",)}
            self.assertEqual(pronounce(word, custom, vocab, True)[0].shape[0], 3)

    def test_split_suffix_and_buffered_next_sentence(self):
        class Split(BytesIO):
            def read1(self, size):
                return self.read(2 if not self.tell() else size)

        state = {"kind": "reading", "turns": {"buffered": True}}
        with (patch("inference.cli.load_network", return_value=MagicMock()),
              patch("inference.cli.vocoder"),
              patch("inference.cli.frame_inputs", side_effect=RuntimeError("captured")) as frames):
            with self.assertRaisesRegex(RuntimeError, "captured"):
                next(stream_audio(Split(b"23rd place. 4th attempt."), {}, state, normalize=expand_ordinals))
            self.assertEqual(frames.call_args.args[1], "twenty third place.")
            self.assertEqual(frames.call_args.kwargs["following"], "fourth attempt.")
