# SPDX-License-Identifier: GPL-3.0-only
"""Context-only choices must not mutate the pronunciation dictionary."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestContext(unittest.TestCase):
    def test_masked_windows(self):
        from inference.models.reading_context import windows, WINDOW
        vocab = {"i": 2, "read": 3, "a": 4, "book": 5, "saw": 6}
        before = windows("i read a book".split(), vocab)
        after = windows("i saw a book".split(), vocab)
        self.assertEqual(before[1], after[1])
        self.assertEqual(before[1][WINDOW-1], 2)
        self.assertEqual(before[1][-2:], [5, 4])
        self.assertNotIn(3, before[1])
        self.assertNotEqual(before[2], after[2])

    def test_tense(self):
        from inference.models.reading_context import choose
        past = [0, 0, 0, 0, 1]
        bare = [0, 0, 1, 0, 0]
        self.assertEqual(choose(["i", "read"], 1, past), "past")
        self.assertEqual(choose(["i", "read"], 1, bare), "bare")
        self.assertEqual(choose(["will", "read"], 1, past), "bare")
        self.assertEqual(choose(["have", "read"], 1, bare), "past")
        self.assertEqual(choose(["to", "wound"], 1, past), "other")
        self.assertEqual(choose(["she", "wound"], 1, past), "verb")
        self.assertEqual(choose(["close", "by"], 0, past), "other")

    def test_read_after_contracted_auxiliary(self):
        from inference.models.reading_context import choose
        past = [0, 0, 0, 0, 1]
        bare = [0, 0, 1, 0, 0]
        for text in ("check i'd read it correctly", "made sure that he'd read it",
                     "asked whether she'd read it before ."):
            words = text.split()
            self.assertEqual(choose(words, words.index("read"), bare), "past")
        for text in ("if i had time , i'd read it", "if she were here , she'd read it",
                     "i'd read it if i had time"):
            words = text.split()
            self.assertEqual(choose(words, words.index("read"), past), "bare")
        for text in ("i'd read it", "asked whether i'd read it before dinner"):
            words = text.split()
            self.assertEqual(choose(words, words.index("read"), bare), "bare")
            self.assertEqual(choose(words, words.index("read"), past), "past")

    def test_read_after_just(self):
        from inference.models.reading_context import choose
        past = [0, 0, 0, 0, 1]
        bare = [0, 0, 1, 0, 0]
        for prefix in ("", "please", "please , he said ,", "we should", "you'll", "try to"):
            words = (prefix+" just read this").split()
            self.assertEqual(choose(words, len(words)-2, past), "bare")
        for prefix in ("i have", "she had", "they've"):
            words = (prefix+" just read it").split()
            self.assertEqual(choose(words, len(words)-2, bare), "past")
        self.assertEqual(choose("she just read it".split(), 2, past), "past")

    def test_occurrences(self):
        from inference.models.reading_context import Context, Roles
        from inference.cli import pronounce
        from inference.frontend.text import SILENCE
        roles = Context(dict(vocab={}, models=[(8, Roles(2, 8).state_dict())])).eval()
        lex = {"have": ("h",), "read": ("ɹ", "iː", "d"), "to": ("t",)}
        vocab = {p: i+1 for i, p in enumerate([SILENCE, "h", "ɹ", "iː", "ɛ", "d", "t"])}
        x, pauses = pronounce("Have read, to read.", lex, vocab, True, roles=roles)
        self.assertEqual(x[:, 2].tolist(), [1, 2, 3, 5, 6, 1, 7, 3, 4, 6, 1])
        self.assertEqual(sorted(pauses), [0, 5, 10])
        self.assertEqual(lex["read"], ("ɹ", "iː", "d"))
        self.assertEqual(roles(["have", "read", ".", "to", "read", "?"]),
                         {1: ("ɹ", "ɛ", "d"), 3: ("ɹ", "iː", "d")})
        self.assertEqual(roles(["nothing", "here"]), {})

    def test_prompt_labels(self):
        from inference.models.reading_context import PAIRS
        from inference.frontend.clauses import TOKEN
        from inference.frontend.text import chunks
        from pathlib import Path
        import json
        for name in ("context", "context-check"):
            path = Path(__file__).resolve().parents[2]/"experiments/protocols"/f"modern-{name}.json"
            data = json.loads(path.read_bytes())
            self.assertEqual(set(data["labels"]), {k for k, _ in data["cases"]})
            for key, text in data["cases"]:
                words = [t for t in TOKEN.findall(chunks(text)) if t in PAIRS]
                for word, label in zip(words, data["labels"][key].split(), strict=True):
                    self.assertIn(label, PAIRS[word][::2])
