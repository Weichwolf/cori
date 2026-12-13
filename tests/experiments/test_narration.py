# SPDX-License-Identifier: GPL-3.0-only
"""Check quotation context scope and stream boundaries."""

from importlib.util import find_spec
from io import BytesIO
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class Narration(unittest.TestCase):
    def test_reporting_verb(self):
        from inference.models.reading_narration import inputs, select
        import torch
        _, x = inputs('“Come back,” she shouted.', semantic=False)
        _, y = inputs('“Come back,” she whispered.', semantic=False)
        self.assertTrue(torch.equal(select(x, "local"), select(y, "local")))
        self.assertFalse(torch.equal(select(x, "verb"), select(y, "verb")))
        self.assertEqual(x[0, 13:15].tolist(), [1., 0.])

    def test_paragraph(self):
        from inference.models.reading_narration import context, layout
        units = layout('He cried.\n\n“Stop!”\n\nShe whispered.')
        self.assertEqual(context(units, 1), ([], []))
        units = layout('He cried. “Stop!” She whispered.')
        self.assertEqual(context(units, 1), (["he", "cried", "."], ["she", "whispered", "."]))

    def test_stream_scope(self):
        from inference.playback.reading_stream import sentences
        from inference.models.reading_narration import inputs
        text = 'He was shouting. “Come back!” she cried.'
        first, second = sentences(BytesIO(text.encode()), tag_gaps=True, inverted=True)
        self.assertIsNone(inputs(first, semantic=False)[1])
        _, limited = inputs(second, semantic=False)
        _, full = inputs(text, semantic=False)
        self.assertEqual(limited[0, 15:17].tolist(), [0., 1.])
        self.assertEqual(full[0, 15:17].tolist(), [1., 1.])

    def test_prior_context(self):
        import torch
        from inference.models.reading_narration import inputs, select
        def embed(segments, device, all_words):
            return torch.tensor([len(w) for tokens, _ in segments for w in tokens]).float()[:, None].expand(-1, 768)
        with patch('inference.models.reading_narration.vectors', embed):
            _, x = inputs('He said, “Go!” She cried.')
            _, y = inputs('He said, “Go!” She whispered.')
        for mode in ("past", "sentence"):
            self.assertTrue(torch.equal(select(x, mode), select(y, mode)))
        self.assertFalse(torch.equal(select(x, "context"), select(y, "context")))

    def test_explicit_calls(self):
        from inference.models.reading_narration import calls
        for t in ('She called out, “Come back!”', '“Come back!” he shouted.'):
            self.assertEqual(len(list(calls(t))), 1)
        for t in ('A horse called Captain, “Come back!”', '“Wait!”\n\nHe shouted.',
                  '“Wait!” he whispered.', '“Come.” She cried.'):
            self.assertFalse(list(calls(t)))

    def test_call_envelope(self):
        import torch
        from inference.models.reading_relative import envelope, STEP
        frames = torch.zeros(1, 60, 12)
        frames[0, ::20, 7] = 1
        frames[0, ::20, -1] = -1
        frames[0, 12:20, 2] = 1
        gain = envelope('“Stop!” he shouted.', frames, dict(calls=dict(median=2., silence=1)))
        self.assertAlmostEqual(float(gain[5*STEP]), 10**.1, places=5)
        self.assertTrue((gain[16*STEP:] == 1).all())
