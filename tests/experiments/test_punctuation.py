# SPDX-License-Identifier: GPL-3.0-only
"""Punctuation windows, sentence boundaries and optional context models."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class PunctuationTests(unittest.TestCase):
    def test_window(self):
        from inference.models.reading_punctuation import window
        vocab = {"[CLS]": 1, "[SEP]": 2, "a": 3, "b": 4, ",": 5, ".": 6}
        tokens, index = window([(["a"], ","), (["b"], ".")], vocab)
        self.assertEqual(tokens, [1, 3, 5, 4, 6, 2])
        self.assertEqual(index, 2)
        for left, right in ((900, 2), (2, 900), (800, 800)):
            tokens, index = window([(["a"]*left, ","), (["b"]*right, "")], vocab)
            self.assertEqual(len(tokens), 512)
            self.assertEqual(tokens[index-1:index+2], [3, 5, 4])

    def test_sentence_pair(self):
        from inference.models.reading_punctuation import sentence_pair
        parts = [(["before"], "."), (["a"], ","), (["b"], ","), (["c"], ";"),
                 (["d"], "?"), (["after"], "")]
        self.assertEqual(sentence_pair(parts, 2),
                         ((["a", ",", "b"], ","), (["c", ";", "d"], "?")))
        self.assertEqual(sentence_pair(parts, 4),
                         ((["a", ",", "b", ",", "c", ";", "d"], "?"), (["after"], "")))

    def test_dispatch(self):
        import torch
        from inference.models.reading_gaps import durations, boundaries, network
        from inference.models.reading_punctuation import network as contextual
        text = "A, B, C. Next!"
        size = len(next(boundaries(text))[2])
        model = contextual(size, 8)
        prior = network(size)
        with torch.no_grad():
            for net, i in ((model, 4), (prior, 8)):
                net[-1].weight.zero_()
                net[-1].bias.fill_(-100)
                net[-1].bias[i] = 0.
        config = dict(states=[model.state_dict()], size=size, width=8, sentence=True)
        with patch('inference.models.reading_punctuation.features', return_value=torch.zeros(3, size)) as vectors:
            self.assertEqual(durations("Hello.", config), [])
            self.assertEqual(durations("Hello. Good day!", config, ","), [None])
            vectors.assert_not_called()
            self.assertEqual(durations(text, config, ","), [200., 200., None])
            self.assertEqual(durations(text, dict(config, prior=prior.state_dict()), ","),
                             [300., 300., None])

    def test_printed_scores(self):
        from experiments.neural.printed_scores import scores
        labels = {"script": {1: ",", 3: ","}}
        rows = [dict(case="script", index=i, variant="model", reference_gap_ms=a,
                     generated_gap_ms=b) for i, (a, b) in enumerate([(0, 0), (0, 80), (0, 500), (60, 0)])]
        self.assertEqual(list(scores(labels, rows)), [("model", ",", 2, 70., 70., 78., 1, 1)])

    def test_yod(self):
        from training.fit.punctuation_trials import restore_yod
        lex = dict(cue=("k", "ʉː"), coo=("k", "ʉː"), cute=("k", "ʉː", "t"),
                   queue=("k", "j", "ʉː"), cube=("k", "ʉː", "b"))
        changes = {"cue": ("k", "j", "ʉː")}
        restore_yod(lex, changes)
        restore_yod(lex, changes)
        self.assertEqual(changes, {"cue": ("k", "j", "ʉː"), "cute": ("k", "j", "ʉː", "t")})
