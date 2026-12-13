# SPDX-License-Identifier: GPL-3.0-only
"""Check blind controls, spectral shaping and the lexical contrast."""

from importlib.util import find_spec
import unittest


class RepeatTests(unittest.TestCase):
    def test_balanced_controls_and_swaps(self):
        from experiments.neural.repeat_pairs import plan
        keys = list("abcdefghijklmnop")
        for seed in (0, 721, 999):
            rows = plan(keys, seed)
            self.assertEqual(rows, plan(keys[::-1], seed))
            self.assertEqual(len(rows), 32)
            for group in (rows[:16], rows[16:]):
                self.assertEqual(sorted(r[0] for r in group), keys)
                self.assertEqual(sum(a == b for _, a, b in group), 4)
            self.assertEqual(sum(a == 0 and b == 1 for _, a, b in rows), 12)
            for key in keys:
                pairs = [(a, b) for k, a, b in rows if k == key and a != b]
                self.assertIn(len(pairs), (1, 2))
                if len(pairs) == 2:
                    self.assertEqual(pairs[0], pairs[1][::-1])

    @unittest.skipUnless(find_spec("torch"), "Optional neural reader")
    def test_shaping_preserves_unvoiced_frames_and_low_voiced_band(self):
        import torch
        from inference.models.reading_codec import shape_correction
        delta = torch.randn(1, 3, 80)
        voice = torch.tensor([[-100., 100., 0.]])
        out = shape_correction(delta, voice, "protected")
        torch.testing.assert_close(out[:, 0], delta[:, 0])
        self.assertEqual(out[0, 1, 0], 0)
        torch.testing.assert_close(shape_correction(delta, voice, "half"), delta/2)
        impulse = torch.zeros_like(delta)
        impulse[0, 1, 40] = 1
        smooth = shape_correction(impulse, voice, "envelope")
        self.assertEqual(int(smooth.count_nonzero()), 9)
        self.assertEqual(smooth[0, 0].sum(), 0)
        with self.assertRaises(ValueError):
            shape_correction(delta, voice, "unknown")

    @unittest.skipUnless(find_spec("torch"), "Optional neural reader")
    def test_hears_retains_vowel_of_hear(self):
        from inference.cli import pronounce
        lex = {"hears": ("c\u0327", "ɪ", "z"), "his": ("h", "ɪ", "z")}
        vocab = {p: i+1 for i, p in enumerate(("#", "c\u0327", "ɪ", "ə", "z", "h"))}
        x, _ = pronounce("Hears his", lex, vocab, clauses=True)
        self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 4, 5, 6, 3, 5, 1])
        for opts in (dict(clauses=False), dict(clauses=True, variants=lex),
                     dict(clauses=True, forms=lambda *_: {0: lex["hears"]})):
            x, _ = pronounce("Hears", lex, vocab, **opts)
            self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 5, 1])
