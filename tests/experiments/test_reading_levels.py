# SPDX-License-Identifier: GPL-3.0-only
"""Check energy contours, boundaries and gradients without any corpus files."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class LevelsTests(unittest.TestCase):
    def test_smooth(self):
        import torch
        from inference.models.reading_levels import smooth
        x = torch.tensor([1., 3., 100., 5., 7.]).view(1, 5, 1)
        mask = x[..., 0] < 100
        torch.testing.assert_close(smooth(x, mask, 3).flatten(), torch.tensor([2., 2., 4., 6., 6.]))
        self.assertFalse(smooth(x, mask & False, 121).any())
        self.assertTrue((smooth(x, mask, 121) == 4).all())

    def test_identity_quiet_and_padding(self):
        import torch
        from inference.models.reading_levels import Levels, WIDTH, STRESS_WIDTH
        mel = torch.randn(2, 24, 80)
        mel[:, 4] = -8
        rows = torch.randn(2, 24, 12+WIDTH+STRESS_WIDTH)
        valid = torch.arange(24)[None] < torch.tensor([[16], [24]])
        for knots in (1, 16):
            model = Levels(16, knots, True)
            with torch.no_grad():
                self.assertTrue(torch.equal(mel, model(mel, rows, valid)))
                model.head[-1].weight.normal_()
                out = model(mel, rows, valid)
                self.assertTrue(torch.equal(out[:, 4], mel[:, 4]))
                self.assertTrue(torch.equal(out[~valid], mel[~valid]))
                torch.testing.assert_close(out[:1, :16], model(mel[:1, :16], rows[:1, :16], valid[:1, :16]))
                expanded = torch.cat((rows[..., :-2], torch.ones(2, 24, 1), rows[..., -2:]), -1)
                torch.testing.assert_close(out, model(mel, expanded, valid))

    def test_uniform_gain_and_mask(self):
        import torch
        from training.fit.level_trials import errors
        target = torch.zeros(1, 50, 80)
        valid = torch.arange(50)[None] < 42
        output = target+.75
        output[:, 42:] = 10
        stats = errors(output, target, valid)
        torch.testing.assert_close(stats, torch.tensor([[0., 0., 0., 0., .75]]))
        output[:, 10:25] -= 1.
        output.requires_grad_()
        errors(output, target, valid)[:, 2:4].sum().backward()
        self.assertTrue(output.grad[:, :42].any())
        self.assertFalse(output.grad[:, 42:].any())

    def test_compare_word_transitions(self):
        from experiments.neural.level_scores import compare
        rows = [dict(case="a", variant=model, word=str(i), index=i, body_level_error_db=error)
                for model, errors in (("base", [2, -1, 1]), ("steady", [1, 1, 1]))
                for i, error in enumerate(errors)]
        result = compare(rows, "base")
        self.assertEqual(result["base"]["mean_db"], [1.3333, 2.5])
        self.assertEqual(result["steady"]["mean_db"], [1., 0.])
        self.assertEqual(result["steady"]["improved"], [1, 1])
        with self.assertRaises(ValueError):
            compare(rows[:-1], "base")

    def test_weak_adjective_ending(self):
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce
        strong = ("ə", "f", "ɛ", "k", "ʃ", "ə", "ɲ", "ej", "t")
        vocab = {p: i+1 for i, p in enumerate([SILENCE, "n", *strong])}
        lex = {"affectionate": strong, "fractionate": strong}
        rows, _ = pronounce("affectionate", lex, vocab, clauses=True)
        self.assertEqual(rows[-4:-1, 2].tolist(), [vocab[p] for p in ("n", "ə", "t")])
        for word, overrides in [("affectionate", lex), ("fractionate", {})]:
            rows, _ = pronounce(word, lex, vocab, clauses=True, variants=overrides)
            self.assertEqual(rows[-3, 2], vocab["ej"])
        self.assertEqual(lex["affectionate"], strong)
