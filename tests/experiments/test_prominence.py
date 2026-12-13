# SPDX-License-Identifier: GPL-3.0-only
"""Word statistics and contextual control adjustments."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class ProminenceTests(unittest.TestCase):
    def test_voiced_halves(self):
        from training.fit.prominence_trials import summarize
        ids = np.array([-1, 0, 0, 0, 0, 0, 0, 1, 1])
        speech = np.array([False]+[True]*5+[False, True, True])
        pitch = np.array([1, 2, 0, 4, 8, 10, 99, 0, 0])
        result = summarize(ids, speech, pitch, pitch > 0, 10)
        np.testing.assert_array_equal(result, [[50, 3, 9, 2, 2], [20, 0, 0, 0, 0]])

    def test_fractional_length(self):
        from inference.models.reading_prominence import retime
        x = np.array([3, 4, 3, 4, 3, 4])
        self.assertEqual(retime(x, np.log(1.1)).sum(), 23)
        self.assertEqual(retime(x, -2.).sum(), 16)
        np.testing.assert_array_equal(retime(x, 0), x)
        self.assertTrue((retime(x, -.3) >= 2).all())

    def test_pause_and_modes(self):
        from inference.models.reading_prominence import apply
        phones = np.zeros((7, 8))
        phones[:, 2] = [1, 2, 3, 1, 2, 3, 1]
        phones[[1, 4], 7] = 1
        counts = np.array([6, 5, 5, 30, 5, 5, 15])
        adjustments = np.array([[1., 1., 1.], [-1., -.4, -.4]])
        result, shift = apply(phones, counts, 1, adjustments, "both")
        self.assertEqual(shift.size, counts.sum())
        self.assertEqual(result[1:3].sum(), 12)
        self.assertEqual(result[4:6].sum(), 8)
        self.assertAlmostEqual(shift[12], .5)
        self.assertAlmostEqual(shift[51], -.2)
        self.assertEqual(shift[30], 0)
        self.assertEqual(result[3], 30)
        np.testing.assert_array_equal(apply(phones, counts, 1, adjustments, "pitch")[0], counts)
        self.assertFalse(apply(phones, counts, 1, adjustments, "duration")[1].any())
        with self.assertRaises(ValueError):
            apply(phones, counts, 1, adjustments[:1], "both")

    def test_padding(self):
        import torch
        from inference.models.reading_prominence import Prominence, WIDTH
        net = Prominence(False, True).eval()
        with torch.no_grad():
            net.head.weight.fill_(.01)
        x = torch.randn(2, 5, WIDTH+1)
        mask = torch.tensor([[True]*5, [True]*3+[False]*2])
        out = net(x, mask)
        torch.testing.assert_close(out[1, :3], net(x[1:, :3], mask[1:, :3])[0])
        self.assertFalse(out[1, 3:].any())

    def test_wordpiece_starts(self):
        from inference.models.reading_semantics import windows
        vocab = {"[CLS]": 1, "[SEP]": 2, "a": 3, "##s": 4, "!": 5}
        self.assertEqual(list(windows(["as", "a"], "!", vocab, all_words=True)),
                         [([1, 3, 4, 3, 5, 2], [1, 3])])

    def test_clause_pace(self):
        from inference.models.reading_prominence import preserve, retime
        duration = np.array([100., 200., 400.])
        delta = preserve(duration, np.array([-.5, .2, .7]))
        self.assertAlmostEqual(np.dot(duration, np.exp(.2*delta)), duration.sum())
        np.testing.assert_allclose(preserve(duration, np.ones(3)), 0, atol=1e-7)
        phones = retime(np.array([6, 6, 6]), np.log(1.2), np.array([False, True, False]))
        self.assertGreater(phones[1], phones[0])
        self.assertEqual(phones.sum(), 22)

    def test_truncated_entries(self):
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce
        vocab = {SILENCE: 1, "ɪ": 2, "ŋ": 3}
        for word in ("travelling", "traveling", "tooting"):
            lex = {word: ("ɪ",)}
            rows, _ = pronounce(word, lex, vocab, clauses=True)
            self.assertEqual(rows[:, 2].tolist(), [1, 2, 3, 1])
            lex[word] = ("ɪ", "ŋ")
            rows, _ = pronounce(word, lex, vocab, clauses=True)
            self.assertEqual(rows[:, 2].tolist(), [1, 2, 3, 1])

    def test_sentence_boundaries(self):
        from training.fit.sentence_pitch import indices
        parts = [(["one", "two"], ",", "", False), (["three"], ".", ",", False),
                 (["four"], ";", ".", False), (["five"], "?", "", True)]
        train, held = indices(parts, "cpu")
        self.assertEqual(train.tolist(), [[0, 1, 2], [3, -1, -1]])
        self.assertEqual(held.tolist(), [[4, -1, -1]])
        with self.assertRaises(ValueError):
            indices([*parts[:1], (["three"], ".", ",", True)], "cpu")

    def test_sentence_attention(self):
        import torch
        from inference.models.reading_prominence import SentencePitch, WIDTH
        net = SentencePitch(16, 2).eval()
        x = torch.randn(2, 6, WIDTH+769)
        valid = torch.arange(6)[None, :] < torch.tensor([[6], [4]])
        with torch.no_grad():
            self.assertFalse(net(x, valid).any())
            net.head[-1].weight.normal_(std=.05)
            out = net(x, valid)
            self.assertFalse(out[..., 0].any())
            self.assertFalse(out[~valid].any())
            torch.testing.assert_close(out[1, :4], net(x[1:, :4], valid[1:, :4])[0])

    def test_pitch_spread(self):
        import torch
        from training.fit.sentence_pitch import objective
        rows = torch.zeros(1, 4, 10)
        rows[0, :3, 3:5] = rows[0, :3, 8:10] = 2
        rows[0, :3, 6:8] = torch.tensor([[-.4, -.2], [0., 0.], [.2, .4]])
        rows[0, 3, 6:8] = 100.
        scores = torch.zeros(1, 4, 3)
        loss, stats = objective(rows, scores, .6)
        self.assertGreater(stats[3], stats[2])
        self.assertGreater(loss, objective(rows, scores, 0.)[0])
        scores[..., 1:] = rows[..., 6:8]*2
        self.assertEqual(objective(rows, scores, .6)[0], 0.)
        scores.requires_grad_()
        objective(torch.zeros_like(rows), scores, .6)[0].backward()
        self.assertFalse(scores.grad.any())

    def test_joined_context_and_word_order(self):
        import torch
        from unittest.mock import patch
        from inference.models.reading_prominence import sentence_vectors
        parts = [(["a", "b"], ",", ""), (["c"], "!", ","), (["d"], ";", "!"),
                 (["e"], "", "")]
        with patch('inference.models.reading_prominence.vectors', return_value=torch.arange(8)[:, None]) as vec:
            out = sentence_vectors(parts, "cpu")
        self.assertEqual(out.flatten().tolist(), [0, 1, 3, 5, 7])
        vec.assert_called_once_with([(["a", "b", ",", "c", "!"], ""),
                                     (["d", ";"], ""), (["e"], "")], "cpu", all_words=True)

    def test_peak_rank_ignores_missing_halves_and_padding(self):
        import torch
        from experiments.neural.peak_trials import peak_loss
        rows = torch.zeros(2, 5, 10)
        rows[0, :4, 3:5] = rows[0, :4, 8:10] = 2
        rows[0, 1, 6] = 1.
        rows[0, 2, 1] = 1.
        rows[0, 4, 1] = 9.
        scores = torch.zeros(2, 5, 3, requires_grad=True)
        loss, stats = peak_loss(rows, scores, 1.)
        self.assertAlmostEqual(stats[4].item(), 240/np.log(2), places=4)
        self.assertEqual(stats[5:].tolist(), [0., 0.])
        loss.backward()
        self.assertFalse(scores.grad[1].any())
        self.assertFalse(scores.grad[0, 4].any())
        self.assertLess(scores.grad[0, 1, 1], 0)
        self.assertGreater(scores.grad[0, 2, 1], 0)
        rows[0, 1, 1] = 2.
        self.assertEqual(peak_loss(rows, scores, 1.)[1][-1], 100.)

    def test_peak_comparison_uses_common_words(self):
        from experiments.neural.peak_scores import compare
        rows = []
        for i, word in enumerate("one two three four five".split()):
            for variant in ("a", "b"):
                rows.append(dict(case="book", index=i, variant=variant, word=word,
                                 original_pitch_hz=[100, 150, 200, 100, 250][i],
                                 generated_pitch_hz=200 if i == (2 if variant == "a" else 3) else 100,
                                 voiced_comparison_frames=1 if variant == "b" and i == 4 else 5))
        result = compare(rows, {"book": "One two, three four five."})
        self.assertEqual(result["a"]["hits"], 1)
        self.assertEqual(result["b"]["hits"], 0)
        self.assertAlmostEqual(result["b"]["gap_cents"], 1200.)
        with self.assertRaises(ValueError):
            compare(rows[:-1], {"book": "One two, three four five."})

    def test_register_and_accents(self):
        import torch
        from inference.models.reading_prominence import contour
        raw = torch.tensor([[[1., 1., 1.], [3., 3., 0.], [8., 5., 2.], [99., 77., 0.]]])
        out = contour(raw, torch.tensor([[1, 0, 1, 0]]), torch.tensor([[True]*3+[False]]))
        torch.testing.assert_close(out[0, :3], torch.tensor([[0., 2.], [3., 3.], [6., 10.]]))

    def test_condition_excludes_labels(self):
        import torch
        from inference.models.reading_prominence import condition
        x = torch.zeros(1, 1)
        base = torch.tensor([[50., 1., 2., 0., 4.]])
        torch.testing.assert_close(condition(x, base), torch.tensor([[0., 1., 2., 0., 1.]]))
        with self.assertRaises(ValueError):
            condition(x, base.repeat(1, 2))

    def test_hierarchy_padding(self):
        import torch
        from inference.models.reading_prominence import SentencePitch, WIDTH
        net = SentencePitch(16, 1, conditioned=True, hierarchy=True).eval()
        with torch.no_grad():
            net.head[-1].weight.normal_(std=.1)
            x = torch.randn(1, 4, WIDTH+1+768+4)
            x[0, :, WIDTH-5] = torch.tensor([1., 0., 1., 0.])
            valid = torch.tensor([[True, True, True, False]])
            result = net(x, valid)
            torch.testing.assert_close(result[:, :3], net(x[:, :3], valid[:, :3]))
            self.assertFalse(result[:, 3].any())

    def test_base_clock(self):
        import torch
        from inference.models.reading_prominence import base_features

        class Reader(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.zeros(()))

            def forward(self, x, valid, *, pitch_only):
                assert pitch_only and valid.all() and not x[..., -3].any()
                return x[..., -1], x[..., -2]

        x = np.ones((6, 5), dtype=np.float32)
        x[-1, 2] = 0
        x[:, -1] = np.arange(6)
        rows = base_features(Reader(), x, np.array([-1, 0, 0, 0, 0, 0]), 0)
        torch.testing.assert_close(rows[:, 1:], torch.tensor([[1.5, 3.5, 2., 2.]]))
