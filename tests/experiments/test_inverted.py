# SPDX-License-Identifier: GPL-3.0-only
"""Verb-first reporting clauses and stream fragmentation."""

from importlib.util import find_spec
from io import BytesIO
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class InvertedTests(unittest.TestCase):
    def test_subject(self):
        from inference.models.reading_relative import spans
        text = '“Take it,” said the girl, “before it melts!”'
        (start, k, end, cues), = spans(text, inverted=True)
        self.assertEqual((start, k, end), (0, 2, 5))
        self.assertEqual(cues[:4], [True, True, False, False])
        self.assertEqual(next(spans('“Why?” asked Tom softly.', inverted=True))[2], 3)

    def test_exclusions(self):
        from inference.models.reading_relative import spans
        for text in ('“Stop!” he said.', '“Stop!” she ran.', '“Stop!” said to be dangerous.',
                     '“Stop.” Said he was going home.', 'I said the driver was late.'):
            self.assertFalse(list(spans(text, inverted=True)))

    def test_stream(self):
        from inference.playback.reading_stream import sentences
        class Fragment(BytesIO):
            def read1(self, n):
                return self.read(1)
        text = '“Why?” asked the guard. “Now!” cried John. “Go!”\nThey left.'
        for reader in (BytesIO, Fragment):
            parts = list(sentences(reader(text.encode()), tag_gaps=True, inverted=True))
            self.assertEqual(parts, ['“Why?” asked the guard.', '“Now!” cried John.', '“Go!”', 'They left.'])
        self.assertEqual(next(sentences(BytesIO(text.encode()), tag_gaps=True)), '“Why?”')
