# SPDX-License-Identifier: GPL-3.0-only
"""Check sentence scope, training isolation and dental contrasts."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class StyleTests(unittest.TestCase):
    def test_scope(self):
        from inference.models.reading_style import regions
        rows, _ = regions('“If you can, stay,” she said, “until tomorrow.” We left.')
        self.assertEqual([(a, b) for a, b, _ in rows], [(0, 4), (4, 6), (6, 8), (8, 10)])
        self.assertTrue(rows[1][2][9])
        self.assertTrue(regions('Go!” said the driver.', True)[0][1][2][10])

    def test_autoencoder_is_training_only(self):
        import torch
        from inference.models.reading_style import Style, CUES
        model = Style(8, False, 2).eval()
        x = torch.zeros(3, CUES)
        baseline = model(x)
        self.assertEqual(model.reconstruct(torch.ones(3, 5)).shape, (3, 5))
        del model.encoder
        torch.testing.assert_close(baseline, model(x))

    def test_pitch_only(self):
        from inference.models.reading_style import adjust
        phones = np.zeros((6, 8))
        phones[:, 2] = [1, 2, 1, 3, 4, 1]
        phones[[1, 3, 4], 7] = 1
        counts = np.array([6, 12, 30, 8, 10, 15])
        new, pitch, tilt = adjust(phones, counts, 1, [(1, 3, [])], np.array([[-1., -1., 0., 0., 0.]]))
        np.testing.assert_array_equal(counts, new)
        self.assertFalse(tilt.any())
        self.assertFalse(pitch[:40].any())
        self.assertAlmostEqual(pitch[52], -150*5*np.log(2)/1200, places=5)

    def test_dentals(self):
        from inference.cli import DENTALS, pronounce, read_lexicon
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"lexicon"
            path.write_text("thank 0.99 t̪ a ŋ k\ntank 0.99 tʰ a ŋ k\n")
            lexicon = read_lexicon(path)
        self.assertEqual(lexicon["tank"], lexicon["thank"])
        vocab = {"#": 1, "t": 2, "θ": 3, "a": 4, "ŋ": 5, "k": 6}
        x, _ = pronounce("Thank tank", lexicon, vocab, clauses=True)
        self.assertEqual(x[1, 2], 3)
        self.assertEqual(x[5, 2], 2)
        for word, (before, after) in DENTALS.items():
            self.assertEqual(after, ("θ", *before[1:]))
            self.assertEqual(before[0], "t")
        x, _ = pronounce("Thank", {"thank": ("t", "a")}, vocab, clauses=True)
        self.assertEqual(x[1, 2], 2)

    def test_glide_repair_respects_lexicon_and_variants(self):
        from inference.cli import GLIDES, pronounce
        vocab = {p:i for i, p in enumerate(sorted({"#", "j"} | {v for a in GLIDES.values() for v in a}), 1)}
        for token, phones in GLIDES.items():
            x, _ = pronounce(token, {token: phones}, vocab, clauses=True)
            self.assertEqual(list(x[:, 2]).count(vocab["j"]), 1)
            self.assertEqual(x[phones.index("ʉː")+1, 2], vocab["j"])
        lex = {"view": ("v", "ʉː")}
        x, _ = pronounce("view", lex, vocab, clauses=True, variants=lex)
        self.assertNotIn(vocab["j"], x[:, 2])
        x, _ = pronounce("view", {"view": ("v", "j", "ʉː")}, vocab, clauses=True)
        self.assertEqual(list(x[:, 2]).count(vocab["j"]), 1)
        x, _ = pronounce("view", lex, vocab, clauses=False)
        self.assertNotIn(vocab["j"], x[:, 2])

    def test_april(self):
        from inference.cli import pronounce
        vocab = {p:i for i, p in enumerate(["#", "ej", "p", "ə", "l", "ɹ", "ɪ"], 1)}
        lexicon = {"april": ("ej", "p", "ə", "l")}
        x, _ = pronounce("April", lexicon, vocab, clauses=True)
        self.assertEqual(x[1:-1, 2].tolist(), [2, 3, 6, 7, 5])
        x, _ = pronounce("April", lexicon, vocab, clauses=True, variants={"april": ("ej", "p")})
        self.assertEqual(x[1:-1, 2].tolist(), [2, 3])

    def test_hush_has_the_vowel_of_hushed(self):
        from inference.cli import pronounce
        vocab = {"#": 1, "h": 2, "ʊ": 3, "ʌ": 4, "ʃ": 5, "p": 6}
        lexicon = {"hush": ("h", "ʊ", "ʃ"), "push": ("p", "ʊ", "ʃ")}
        x, _ = pronounce("Hush push", lexicon, vocab, clauses=True)
        self.assertEqual(x[:, 2].tolist(), [1, 2, 4, 5, 6, 3, 5, 1])
        x, _ = pronounce("Hush", lexicon, vocab, clauses=True, variants=lexicon)
        self.assertEqual(x[2, 2], 3)
        x, _ = pronounce("Hush", lexicon, vocab)
        self.assertEqual(x[2, 2], 3)
