# SPDX-License-Identifier: GPL-3.0-only
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch speech lab")
class Streaming(unittest.TestCase):
    def test_joins_stop_at_gaps_and_sentence_ends(self):
        from clause_batches import reading_ranges
        spans = [[0, 10, 0, 2, ["a"], ","], [10, 20, 2, 4, ["b"], "."],
                 [20, 30, 4, 6, ["c"], ","], [40, 50, 8, 10, ["d"], "!"]]
        lengths = [9, 8, 9, 8]
        self.assertEqual(list(reading_ranges(spans, lengths, True)), [(0, 17), (17, 9), (26, 8)])
        self.assertEqual(list(reading_ranges(spans, lengths, False)),
                         [(0, 9), (9, 8), (17, 9), (26, 8)])

    def test_incremental_input(self):
        from reading_stream import sentences
        class Fragmented(BytesIO):
            def read1(self, n):
                return self.read(1)
        text = 'Dr. Brown, don’t go. “Why?” A line\nNext line'
        self.assertEqual(list(sentences(Fragmented(text.encode()))),
                         ['Dr. Brown, don’t go.', '“Why?”', 'A line', 'Next line'])

    def test_bounded_input(self):
        from reading_stream import sentences
        parts = list(sentences(BytesIO(b"One, two three four five six seven"), limit=3))
        self.assertEqual(parts, ["One,", "two three four", "five six seven"])
        self.assertFalse(list(sentences(BytesIO(b"\n...\n"))))

    def test_before_eof(self):
        from reading_stream import sentences
        class OpenPipe:
            def read(self, n):
                if hasattr(self, "read_once"):
                    raise AssertionError("Waited for more input")
                self.read_once = True
                return b"Read this now. "
        self.assertEqual(next(sentences(OpenPipe())), "Read this now.")

    def test_silence(self):
        from reading_stream import trailing_frames
        self.assertGreater(trailing_frames('Yes.', 1, 6), trailing_frames('Yes!', 1, 6))
        self.assertLess(trailing_frames('Why?”', 200, 6), 80)

    def test_halo_and_encoding(self):
        import torch
        from reading_stream import RATE, STEP, blocks, pcm, write
        def decode(mel):
            padded = torch.nn.functional.pad(mel[:, :, 0], (1, 1), mode="replicate")
            signal = (padded[:, :-2]+padded[:, 2:])/2
            return signal.repeat_interleave(STEP, dim=-1)
        mel = torch.linspace(-.5, .5, 97)[None, :, None]
        actual = torch.cat(list(blocks(mel, decode)))
        torch.testing.assert_close(actual, decode(mel)[0], atol=0, rtol=0)
        raw = b"".join(pcm(mel, decode))
        self.assertEqual(len(raw), 97*STEP*2)
        np.testing.assert_array_equal(np.frombuffer(raw, "<i2")[[0, -1]], [0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"stream.wav"
            write(pcm(mel, decode), path)
            with wave.open(str(path)) as stream:
                self.assertEqual(stream.getframerate(), RATE)
                self.assertEqual(stream.readframes(stream.getnframes()), raw)
