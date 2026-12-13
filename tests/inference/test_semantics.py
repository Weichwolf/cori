# SPDX-License-Identifier: GPL-3.0-only
"""Text windows, alignment targets and deployment of semantic phrase models."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class SemanticTests(unittest.TestCase):
    def test_wordpieces(self):
        from inference.models.reading_semantics import pieces
        vocab = {"[UNK]": 0, "lend": 1, "##ing": 2, "'": 3, "s": 4, "len": 5}
        self.assertEqual(pieces("lending's", vocab), [1, 2, 3, 4])
        self.assertEqual(pieces("lenders", vocab), [0])
        self.assertEqual(pieces("s"*101, vocab), [0])

    def test_windows(self):
        from inference.models.reading_semantics import windows
        vocab = {"[CLS]": 1, "[SEP]": 2, ".": 3, "a": 4, "b": 5, "##s": 6}
        words = ["a", "bs"]*600
        pairs = []
        for tokens, cuts in windows(words, ".", vocab):
            self.assertLessEqual(len(tokens), 512)
            pairs.extend((tokens[i-1], tokens[i]) for i in cuts)
        self.assertEqual(pairs, [(6, 4) if i%2 == 0 else (4, 5)
                                 for i in range(2, len(words)-1)])
        self.assertEqual(list(windows(words[:4], ".", vocab)),
                         [([1, 4, 5, 6, 4, 5, 6, 3, 2], [4])])

    def test_targets(self):
        from training.fit.semantic_trials import labels
        frames = np.repeat(np.arange(6), [4, 4, 18, 4, 2, 4])
        hz = np.array([0, 160, 0, 200, 170, 0])[frames]
        rows = list(labels(hz, frames, ["p", "a", "#", "b", "c", "d"],
                           np.array([0, 1, 3, 4, 5]), 6))
        self.assertEqual(rows, [(180, 160., 200.), (0, 200., 0.)])

    def test_boundaries(self):
        import torch
        from inference.models.reading_boundaries import LEVELS, predict
        with patch('inference.models.reading_semantics.score', return_value=torch.tensor([
                [.9, .8, .7, .5, .4, .3, .2], [.8]*7, [.2]*7])) as score:
            bundle = dict(semantic=True, levels=LEVELS)
            gaps = predict("I see, she has come back. He went out too late.", bundle)
            self.assertEqual(gaps, {4: .18, 8: .5})
            self.assertEqual([r[0] for r in score.call_args.args[0]], [2, 6])
            self.assertEqual(predict("I see.", bundle), {})

    def test_padding_mask(self):
        import torch
        from inference.models.reading_semantics import encode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            prefix = "bert.embeddings."
            weights = {prefix+n+"_embeddings.weight": torch.randn(6, 768)
                       for n in ("word", "position", "token_type")}
            layer = "bert.encoder.layer.0."
            for name in (prefix, layer+"attention.output.", layer+"output."):
                weights[name+"LayerNorm.gamma"] = torch.ones(768)
                weights[name+"LayerNorm.beta"] = torch.zeros(768)
            for name in ("attention.self.query", "attention.self.key", "attention.self.value",
                         "attention.output.dense", "intermediate.dense", "output.dense"):
                weights[layer+name+".weight"] = torch.eye(768)
                weights[layer+name+".bias"] = torch.zeros(768)
            x = torch.tensor([[1, 2, 3, 0, 0], [2, 4, 3, 1, 2]])
            torch.testing.assert_close(encode(x, weights, 1)[0, :3],
                                       encode(x[:1, :3], weights, 1)[0])

    def test_encoder_device_aliases(self):
        from inference.models.reading_semantics import encoder
        with patch("torch.cuda.current_device", return_value=1), patch('inference.models.reading_semantics._encoder') as load:
            for alias, key in (("cuda", "cuda:1"), ("cuda:1", "cuda:1"),
                               ("cuda:0", "cuda:0"), ("cpu", "cpu")):
                encoder(alias)
                load.assert_called_with(key)
