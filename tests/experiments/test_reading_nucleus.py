# SPDX-License-Identifier: GPL-3.0-only
"""Verify primary-vowel selection and joint prosody adjustments."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class NucleusTests(unittest.TestCase):
    def test_anchors_and_clock(self):
        from inference.frontend.clauses import stress_features, word_features
        from inference.models.reading_nucleus import describe, retime, FRAME
        words = ["the", "last", "reminder"]
        labels = ["#", "d", "ə", "l", "a", "s", "t", "#", "ɹ", "ɪ", "m", "aj", "n", "d", "ə", "#"]
        starts = np.zeros(len(labels))
        starts[[1, 3, 8]] = 1
        stress = stress_features(words, labels, starts, {("reminder", 3): 1})
        phones = np.zeros((len(labels), 10))
        phones[:, 7] = starts
        phones[:, 2] = [1 if p == "#" else 2 for p in labels]
        features = word_features(words, ".")[(starts.cumsum()-1).astype(int)]
        counts = np.full(len(labels), 10)
        extra, index, ids = describe(np.column_stack((phones, features, stress)), counts, 1)
        self.assertEqual(index.tolist(), [4, 11])
        self.assertEqual(ids.tolist(), [1, 2])
        np.testing.assert_allclose(extra[:, 0], np.array([20, 40, 70])*FRAME)
        scores = np.array([[1, 0, 0], [-1, 0, 0]])
        result = retime(counts, index, scores)
        self.assertEqual(np.flatnonzero(result != counts).tolist(), [4, 11])
        self.assertEqual(result[index].tolist(), [13, 7])

    def test_contour_has_local_support(self):
        from inference.models.reading_nucleus import contour
        y = contour(np.array([5, 8, 4]), [1], [[0, 1, -1]])
        self.assertEqual(len(y), 17)
        self.assertFalse(y[:4].any() or y[14:].any())
        self.assertAlmostEqual(float(y[6]), .475)
        np.testing.assert_allclose(y[4:14], -y[4:14][::-1])

    def test_joint_objective_and_gradient(self):
        import torch
        from experiments.neural.nucleus_trials import loss
        rows = torch.zeros(1, 5, 10)
        rows[:, 0, 0] = 100
        rows[:, 0, 5] = 120
        rows[:, 0, 3:5] = rows[:, 0, 8:10] = 2
        rows[:, 0, 6:8] = torch.tensor([.5, -.5])
        scores = torch.zeros(1, 5, 3, requires_grad=True)
        value, stats = loss(rows, scores, (1., 1., 1.6))
        self.assertEqual(stats[0], 20.)
        value.backward()
        self.assertEqual(scores.grad[0, 0].sign().tolist(), [-1., -1., 1.])
        self.assertFalse(scores.grad[:, 1:].any())

    def test_output_shape_and_padding(self):
        import torch
        from inference.models.reading_nucleus import Nucleus, WIDTH
        net = Nucleus(16, 1, 8).eval()
        x = torch.zeros(1, 5, WIDTH+773)
        valid = torch.arange(5)[None] < 3
        y = net(x, valid)
        self.assertEqual(y.shape, (1, 5, 3))
        self.assertFalse(y.any())
        with torch.no_grad():
            net.head[-1].weight.normal_()
            out = net(x, valid)
            self.assertFalse(out[:, 3:].any())
            torch.testing.assert_close(out[:, :3], net(x[:, :3], valid[:, :3]))

    def test_refund_noun_and_verb(self):
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce
        reduced = ("ɹ", "ɪ", "f", "ʌ", "n", "d")
        lex = dict(refund=reduced, the=("ə",), store=("s",), full=("f",), to=("t",))
        vocab = {p: i+1 for i, p in enumerate([SILENCE, "iː", "ə", "s", "t", *reduced])}

        def vowel(text, **options):
            rows, _ = pronounce(text, lex, vocab, clauses=True, **options)
            return rows[-6, 2]

        self.assertEqual(vowel("the refund"), vocab["iː"])
        self.assertEqual(vowel("the full refund"), vocab["iː"])
        self.assertEqual(vowel("the store refund"), vocab["ɪ"])
        self.assertEqual(vowel("to refund"), vocab["ɪ"])
        self.assertEqual(vowel("the refund", variants={"refund": reduced}), vocab["ɪ"])
        self.assertEqual(lex["refund"], reduced)
