# SPDX-License-Identifier: GPL-3.0-only
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch speech lab")
class Streaming(unittest.TestCase):
    def test_joins_stop_at_gaps_and_sentence_ends(self):
        from training.corpus.clause_batches import reading_ranges
        spans = [[0, 10, 0, 2, ["a"], ","], [10, 20, 2, 4, ["b"], "."],
                 [20, 30, 4, 6, ["c"], ","], [40, 50, 8, 10, ["d"], "!"]]
        lengths = [9, 8, 9, 8]
        self.assertEqual(list(reading_ranges(spans, lengths, True)), [(0, 17), (17, 9), (26, 8)])
        self.assertEqual(list(reading_ranges(spans, lengths, False)),
                         [(0, 9), (9, 8), (17, 9), (26, 8)])

    def test_incremental_input(self):
        from inference.playback.reading_stream import sentences
        class Fragmented(BytesIO):
            def read1(self, n):
                return self.read(1)
        text = 'Dr. Brown, don’t go. “Why?” A line\nNext line'
        self.assertEqual(list(sentences(Fragmented(text.encode()))),
                         ['Dr. Brown, don’t go.', '“Why?”', 'A line', 'Next line'])

    def test_bounded_input(self):
        from inference.playback.reading_stream import sentences
        parts = list(sentences(BytesIO(b"One, two three four five six seven"), limit=3))
        self.assertEqual(parts, ["One,", "two three four", "five six seven"])
        self.assertFalse(list(sentences(BytesIO(b"\n...\n"))))

    def test_before_eof(self):
        from inference.playback.reading_stream import sentences
        class OpenPipe:
            def read(self, n):
                if hasattr(self, "read_once"):
                    raise AssertionError("Waited for more input")
                self.read_once = True
                return b"Read this now. "
        self.assertEqual(next(sentences(OpenPipe())), "Read this now.")

    def test_buffered_context_does_not_wait_or_cross_paragraphs(self):
        from inference.playback.reading_stream import sentence_windows

        class OpenPipe:
            def __init__(self, first):
                self.first = first

            def read(self, n):
                if hasattr(self, "read_once"):
                    raise AssertionError("Waited for new input")
                self.read_once = True
                return self.first

        cases = [
            (b"Ready? Yes. ", ("Ready?", "Yes.")),
            (b"Ready? Yes.", ("Ready?", "Yes.")),
            (b"Ready? Dr.", ("Ready?", "")),
            (b"Ready? Par", ("Ready?", "")),
            (b"Ready?\n\nYes. ", ("Ready?", "")),
            (b"Ready? ", ("Ready?", "")),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                windows = sentence_windows(OpenPipe(text), paragraphs=True, peek=True)
                self.assertEqual(next(windows), expected)
        actual = list(sentence_windows(BytesIO(b"Ready?\n\nYes. "), paragraphs=True, peek=True))
        self.assertEqual(actual, [("Ready?", ""), ("\n\nYes.", "")])

    def test_silence(self):
        from inference.playback.reading_stream import trailing_frames
        self.assertGreater(trailing_frames('Yes.', 1, 6), trailing_frames('Yes!', 1, 6))
        self.assertLess(trailing_frames('Why?”', 200, 6), 80)

    def test_waveform_pauses_edit_dialogue_and_streamed_seams(self):
        import torch
        from inference.models.vocoder import RATE, STEP
        from inference.playback.reading_pauses import WaveformPauses

        clock = (np.array([6, 2, 12, 3, 36]), [2])
        second = (np.array([6, 3, 18]), [])
        final = (np.array([6, 3, 17]), [])
        traces = []
        player = WaveformPauses({"within_paragraph": True}, lambda x, gain: traces.append((x, gain)))

        def piece(clock, phones, base):
            count = sum(clock[0])
            x = torch.zeros((1, count, 12))
            x[0, :, 2] = torch.tensor(np.repeat(phones, clock[0]))
            pcm = np.arange(base, base+count*STEP, dtype="<i2")
            gain = torch.arange(base, base+count*STEP, dtype=torch.float32)
            return x, gain, pcm

        left = piece(clock, [1, 2, 1, 3, 1], 0)
        middle = piece(second, [1, 4, 1], 1000)
        right = piece(final, [1, 5, 1], 2000)

        def stream(pcm):
            for i in range(0, len(pcm), 1199):
                yield pcm[i:i+1199].tobytes()

        with patch("inference.models.reading_turns.predict", side_effect=[[.2], [.3], [], []]):
            result = player.play('“Is it ready?” she asked.', clock, *left[:2], stream(left[2]))
            start = next(result)
            self.assertEqual(start, left[2][:1199].tobytes())
            following = player.play("We waited.", second, *middle[:2], stream(middle[2]))
            paragraph = player.play("\n\nEnough.", final, *right[:2], stream(right[2]))
            pcm = np.frombuffer(b"".join((start, *result, *following, *paragraph, *player.finish())), "<i2")

        x = torch.cat([row[0] for row in traces], dim=1)[0]
        gain = torch.cat([row[1] for row in traces])
        speech = x[:, 2] != 1
        controls = torch.cat([piece[0] for piece in (left, middle, right)], dim=1)[0]
        original = controls[:, 2] != 1
        self.assertEqual(len(pcm), len(x)*STEP)
        self.assertEqual(len(gain), len(pcm))
        self.assertEqual(torch.nonzero(speech).flatten().tolist(), [
            6, 7, *range(8+round(.2*RATE/STEP), 11+round(.2*RATE/STEP)),
            *range(11+round(.2*RATE/STEP)+round(.3*RATE/STEP), 14+round(.2*RATE/STEP)+round(.3*RATE/STEP)),
            *range(len(x)-20, len(x)-17),
        ])
        torch.testing.assert_close(x[speech], controls[original], rtol=0, atol=0)
        expected = np.concatenate((left[2], middle[2], right[2])).reshape(-1, STEP)[original.numpy()]
        np.testing.assert_array_equal(pcm.reshape(-1, STEP)[speech.numpy()], expected)
        np.testing.assert_array_equal(gain.reshape(-1, STEP)[speech], torch.cat([
            piece[1] for piece in (left, middle, right)]).reshape(-1, STEP)[original])
        np.testing.assert_array_equal(pcm[-(18+sum(final[0]))*STEP:], np.r_[middle[2][-18*STEP:], right[2]])

    def test_pause_decoder(self):
        import torch
        from inference.models.reading_air import Air, blend, texture
        from inference.playback.reading_stream import STEP, blocks
        with torch.random.fork_rng(devices=[]):
            net = torch.nn.Module()
            net.air = Air(8)
            mel = torch.full((1, 67, 80), -9.)
            x = torch.zeros(1, 67, 12)
            for start, count, phone in ((0, 10, 1), (10, 15, 2), (25, 42, 1)):
                section = x[:, start:start+count]
                section[..., 2] = phone
                section[..., -2] = np.log(count/7)
                section[..., -1] = (torch.arange(count)+.5)*2/count-1
            mel[:, 45:47] = -3.
            state = torch.get_rng_state()
            layer = texture(net, "Read this.", x, mel)
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            other = texture(net, "Read this.", x, mel)
            self.assertTrue(torch.equal(layer[0], other[0]))
            weight = layer[1][0]
            self.assertEqual(weight[:29*STEP].count_nonzero(), 0)
            self.assertEqual(weight[38*STEP], 1)
            self.assertEqual(weight[45*STEP+STEP//2], 0)
            self.assertEqual(weight[-4*STEP:].count_nonzero(), 0)
            def decode(m):
                return m[..., 0].repeat_interleave(STEP, dim=-1)
            full = blend(decode(mel), layer)[0]
            piecewise = torch.cat(list(blocks(mel, decode, size=17, layer=layer)))
            torch.testing.assert_close(full, piecewise, rtol=0, atol=0)

    def test_halo_and_encoding(self):
        import torch
        from inference.playback.reading_stream import RATE, STEP, blocks, pcm, write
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
