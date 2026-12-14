# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from inference.cli import pronounce
from inference.frontend.lexicon import read_lexicon
from inference.frontend.reader_ties import READINGS


def spoken(lexicon, word="sin", clauses=True, **kwargs):
    labels = ["#", *sorted({p for forms in READINGS.values() for form in forms for p in form})]
    vocab = {p: i for i, p in enumerate(labels, 1)}
    features, _ = pronounce(word, lexicon, vocab, clauses, **kwargs)
    return tuple(labels[int(i)-1] for i in features[1:-1, 2])


class ReaderTiesTest(TestCase):
    def load(self, lines, rules=False):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/"pronunciation.dict"
        path.write_text(lines)
        if rules:
            path.with_name("pronunciation-rules.json").write_text('{"derive":true}')
        return read_lexicon(path)

    def test_spoken_variants_leave_alignment_dictionary_unchanged(self):
        lex = self.load("".join(f"{w} 0.99 {' '.join(p)}\n" for w, forms in READINGS.items()
                                for p in forms), rules=True)
        for word, (original, preferred) in READINGS.items():
            with self.subTest(word=word):
                self.assertEqual(spoken(lex, word), preferred)
                self.assertEqual(spoken(lex, word, clauses=False), original)
                self.assertEqual(lex[word], original)

    def test_weighted_custom_entries_and_updated_lexicon(self):
        for lines in ("sin s iː n", "sin 1 s iː n\nsin 0.9 s ɪ n",
                      "sin 0.7 s iː n\nsin 0.7 s ɪ n\nsin 1 s iː n"):
            self.assertEqual(spoken(self.load(lines)), ("s", "iː", "n"))
        lex = self.load("sin s iː n\nsin s ɪ n")
        self.assertEqual(spoken(lex, variants={"sin": lex["sin"]}), lex["sin"])
        lex["sin"] = ("s", "ɛ", "n")
        self.assertEqual(spoken(lex), lex["sin"])

    def test_contextual_pronunciation_has_priority(self):
        lex = self.load("sin s iː n\nsin s ɪ n")
        self.assertEqual(spoken(lex, forms=lambda tokens, source: {0: source["sin"]}), lex["sin"])
