# SPDX-License-Identifier: GPL-3.0-only
"""Check title spacing and sentence context in the neural reader."""

from importlib.util import find_spec
from io import BytesIO
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class Phrasing(unittest.TestCase):
    def test_forced_gaps(self):
        from inference.models.reading_paragraphs import merge_layout
        breaks = {2: .2, 3: .3, 5: .1, 8: .25}
        merge_layout("\n\nFirst things first\n\nNext\n\n\nWe had to find a place.\n\n",
                     {2: 900, 3: 2370}, breaks)
        self.assertEqual(breaks, {3: .9, 4: 2.37, 8: .25})

    def test_punctuation(self):
        from inference.models.reading_paragraphs import unmarked
        self.assertEqual(unmarked("Here.\n\n\nLook,\n\nthere!\n\nGo\non.", {}), {})

    def test_stream(self):
        from inference.playback.reading_stream import sentences, RATE, STEP
        from inference.models.reading_paragraphs import lead
        class Split(BytesIO):
            def read1(self, n):
                return self.read(1)
        config = dict(layout={2: 900, 3: 2370}, median=1450)
        stream = Split(b"Home\r\n \r\n\r\n\nWe waited.\n\n\nThen left.")
        a, b, c = sentences(stream, paragraphs=True, layout=True)
        self.assertEqual(b, "\n\n\nWe waited.")
        self.assertEqual(lead((a, 20), b, config, 5), round(2.37*RATE/STEP)-20)
        self.assertEqual(lead((b, 20), c, config, 5), round(1.45*RATE/STEP)-20)

    def test_context(self):
        import torch
        from inference.models.reading_phrasing import features
        parts = [(["yes"], ",", ""), ("we will be there".split(), ".", ",")]
        with patch('inference.models.reading_phrasing.sentence_vectors', return_value=torch.arange(5.)[:, None]):
            self.assertEqual(features(parts, "cpu")[:, -2:].tolist(), [[.5, .75]])
            with self.assertRaises(ValueError):
                features(parts[1:], "cpu")

    def test_padding(self):
        import torch
        from training.fit.breath_trials import loss
        z = torch.zeros(1, 3, 15, requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        value = loss(z, torch.ones(1, 3, 7), valid, True, .1)
        value.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(z.grad[0, 2].any())
        self.assertTrue(z.grad[0, 0, 11:].abs().all())
