# SPDX-License-Identifier: GPL-3.0-only
from contextlib import redirect_stderr
import io
from types import SimpleNamespace
import unittest

from experiments.neural.vits_long import partition
from inference.cli import parse_args
from inference.playback.vits import audio
from training.corpus.vits_data import long_units


class LongVitsTest(unittest.TestCase):
    def test_preserve_trailing_clause_and_break_at_gaps(self):
        spans = [(0, 500, 0, 1, [], ","), (500, 1200, 1, 4, [], ","),
                 (1200, 1700, 4, 5, [], "."), (1700, 2000, 5, 7, [], ","),
                 (2001, 2100, 7, 8, [], ",")]
        self.assertEqual(list(long_units(spans)), [spans[:2], [spans[2]], [spans[3]], [spans[4]]])

    def test_unselected_examples_in_validation_chapters_stay_out(self):
        entries = [dict(track=track, id=f"{track}-{index}") for track in (8, 9, 801, 802, 803)
                   for index in range(12)]
        fit, held, tracks = partition(entries, {"0": [8]})
        self.assertEqual(len(tracks), 3)
        self.assertEqual(len(held), 24)
        self.assertEqual(len(fit), 24)
        self.assertIn(8, tracks)
        self.assertFalse(set(tracks) & {entries[i]["track"] for i in fit})

    def test_cli(self):
        for argv in (["vits-piper", "--stream"], ["vits-piper", "Hello.", "--backend", "cpu"]):
            self.assertEqual(parse_args(argv)[1].engine, "vits-piper")
        for flag in (["--vocoder", "hifi"], ["--coreml", "folder"], ["--backend", "cuda"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse_args(["vits-piper", "Hello.", *flag])

    def test_gaps_only_between_chunks(self):
        class Voice:
            def synthesize(self, text, settings):
                yield SimpleNamespace(audio_int16_bytes=text.encode())

        stream = io.BytesIO(b"Hello. Welcome.")
        result = list(audio(stream, Voice(), SimpleNamespace(sentence_silence=.4)))
        self.assertEqual(result, [b"Hello.", bytes(17640), b"Welcome."])
