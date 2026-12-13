# SPDX-License-Identifier: GPL-3.0-only
"""Function words use the next sound inside the current punctuation unit."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestForms(unittest.TestCase):
    def setUp(self):
        from inference.models.reading_forms import Forms
        self.forms = Forms(dict(phones=[], weights={"the": []}))
        self.lex = {"the": ("d", "ə"), "hour": ("aw",), "union": ("j",)}

    def test_sound_and_occurrence(self):
        self.assertEqual(self.forms("the hour , the union".split(), self.lex),
                         {0: ("d", "iː"), 2: ("d", "ə")})
        self.assertEqual(self.lex["the"], ("d", "ə"))

    def test_punctuation(self):
        self.assertEqual(self.forms("the ... hour the".split(), self.lex),
                         {0: ("d", "ə"), 2: ("d", "ə")})

    def test_custom_entry(self):
        self.lex["the"] = ("ð", "ə")
        self.assertEqual(self.forms(["the", "hour"], self.lex), {})

    def test_model(self):
        import torch
        from inference.models.reading_forms import Forms, model
        net = model(7, 4)
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.copy_(torch.tensor([0., 1., 2., 3.]))
        forms = Forms(dict(phones=[], weights={"and": [net.state_dict()]}))
        self.assertEqual(forms(["and"], {"and": ("ə", "n")}), {0: ("a", "n", "d")})

    def test_checkpoint_opt_in(self):
        from inference.cli import pronounce
        from inference.frontend.text import SILENCE
        vocab = {p: i+1 for i, p in enumerate([SILENCE, "d", "ə", "iː", "aw", "j"])}
        text = "The hour, the union."
        old, _ = pronounce(text, self.lex, vocab, True)
        new, _ = pronounce(text, self.lex, vocab, True, forms=self.forms)
        flipped, _ = pronounce(text, self.lex, vocab, True, variants={"hour": ("j",)},
                               forms=self.forms)
        self.assertEqual(old[2, 2], 3)
        self.assertEqual(new[:, 2].tolist(), [1, 2, 4, 5, 1, 2, 3, 6, 1])
        self.assertEqual(flipped[2, 2], 3)
