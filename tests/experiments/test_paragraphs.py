# SPDX-License-Identifier: GPL-3.0-only
"""Paragraph detection, punctuation scope and streaming clock tests."""

from importlib.util import find_spec
from io import BytesIO
import unittest

from inference.models.reading_paragraphs import offsets


class Layout(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(offsets("On 12 May.\r\n \r\nHello.\nNext.\n\nEnd."), {4, 6})
        self.assertEqual(offsets("Read this.\nNow read that."), set())


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class ParagraphTests(unittest.TestCase):
    def test_fragmentation(self):
        from inference.playback.reading_stream import sentences
        class Split(BytesIO):
            def read1(self, n):
                return self.read(1)
        text = '“Stop!”\r\n \r\nHe did.\nThen she went.\n\n\nDone'
        expected = ['“Stop!”', '\n\nHe did.', 'Then she went.', '\n\nDone']
        for reader in (BytesIO, Split):
            self.assertEqual(list(sentences(reader(text.encode()), paragraphs=True, tag_gaps=True)), expected)
            self.assertEqual(list(sentences(reader(text.encode()))), [s.strip() for s in expected])

    def test_source_reopens_quote_after_paragraph(self):
        from training.fit.dialogue_trials import restore
        from experiments.neural.dialogue_scripts import insert
        from inference.models.reading_paragraphs import quote_seams

        source = '“Wait.”\n\n“Now?”'
        text = 'wait.\n\nnow?'
        (_, (flags, reopened)), = restore(source, [dict(id="sample", text=text)], reopenings=True)
        self.assertEqual(flags, [True, True])
        self.assertEqual(reopened, [False, True])
        rebuilt = insert(text, flags, reopened)
        self.assertEqual(rebuilt, source.lower())
        for sample, expected in ((rebuilt, True), ('“Wait.\n\nNow?”', False)):
            (_, index, x), = quote_seams(sample)
            self.assertEqual((index, x[10:13]), (1, [True, True, expected]))

    def test_quote_duration_accounts_for_emitted_tail(self):
        from unittest.mock import patch
        from inference.models.reading_paragraphs import apply, lead
        from inference.models.vocoder import RATE, STEP

        config = dict(median=1400, quote={"residual": True})
        counts = [6, 8, 9, 10, 6]
        with patch('inference.models.reading_paragraphs.quote_duration', return_value=900) as predict:
            apply('“Wait.”\n\n“Now?”', config, [2], counts)
            offline = predict.call_args.args
            streaming = lead(('“Wait.”', 45), '\n\n“Now?”', config, 6)
            self.assertEqual(offline, predict.call_args.args)
        self.assertEqual(counts[2], round(.9*RATE/STEP))
        self.assertEqual(counts[2], streaming+45)

    def test_only_paragraphs(self):
        from inference.models.reading_paragraphs import apply, lead
        from inference.models.vocoder import RATE, STEP
        config = dict(median=1450)
        counts = [6, 7, 8, 9, 10, 11]
        apply("Dr. Smith left.\nWe stayed,\n\nthen ran!\n\nIt was late.", config, [1, 3, 4], counts)
        frames = round(1.45*RATE/STEP)
        self.assertEqual(counts, [6, 7, 8, 9, frames, 11])
        self.assertEqual(lead(("Then ran!", 40), "\n\nIt was late.", config, 6), frames-40)
        self.assertEqual(lead(("Then ran!", frames), "\n\nIt was late.", config, 6), 6)
        self.assertEqual(lead(("Then ran!", 40), "It was late.", config, 6), 6)
        self.assertEqual(lead(("Then ran", 40), "\n\nIt was late.", config, 6), 6)

    @unittest.skipUnless(find_spec("parselmouth") and find_spec("scipy"), "Waveform diagnostics")
    def test_quiet(self):
        import numpy as np
        from experiments.neural.paragraph_playback import quiet
        wave = np.ones(32000)
        wave[8000:24000] = .01
        self.assertEqual(quiet(wave, 16000, .6, 1.4, 30), 1000)
        self.assertEqual(quiet(wave, 16000, .6, 1.4, 45), 0)
