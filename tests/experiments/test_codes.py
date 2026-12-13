# SPDX-License-Identifier: GPL-3.0-only
"""Guard clause templates, training targets and text-only selection."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class CodeTests(unittest.TestCase):
    def test_interpolation(self):
        import torch
        from inference.models.reading_codes import basis
        valid = torch.tensor([[True, False, False], [True, True, True]])
        grid = basis(valid)
        torch.testing.assert_close(grid.sum(-1), valid.float())
        self.assertEqual(grid[0, 0].tolist(), [0, 0, 0, .5, .5, 0, 0, 0])
        torch.testing.assert_close(grid[1, 0], grid[1, -1].flip(0))

    def test_unsupported_halves_and_padding(self):
        import torch
        from experiments.neural.code_teacher import examples
        rows = torch.full((2, 11), 3.)
        rows[:, 6:8] = 4.
        rows[0, 8] = 1
        rows[1, 4] = 0
        _, _, _, delta, mask = examples(rows, torch.tensor([[0, 1, -1]]))
        self.assertEqual(mask.tolist(), [[[1, 0, 1], [1, 1, 0], [0, 0, 0]]])
        self.assertEqual(delta.tolist(), [[[0, 0, 2], [0, 2, 0], [0, 0, 0]]])

    def test_hard_teacher_and_gradient(self):
        import torch
        from inference.models.reading_codes import basis
        from experiments.neural.code_teacher import Teacher
        net = Teacher(8)
        grid = basis(torch.ones(3, 2, dtype=torch.bool))
        out, prob = net(torch.ones(3, 48), grid)
        torch.testing.assert_close(out, grid @ net.knots.tanh()[prob.argmax(1)])
        out.sum().backward()
        self.assertGreater(net.encoder[-1].weight.grad.abs().sum(), 0)

    def test_text_only_choices_and_padding(self):
        import torch
        from inference.models.reading_prominence import sentence_model, WIDTH
        config = dict(codes=2, residual=False, width=8, depth=1, choice="top", rhythm=True)
        net = sentence_model(config).eval()
        self.assertFalse(any("encoder" in key for key in net.state_dict()))
        with torch.no_grad():
            net.book[0].fill_(-1)
            net.book[1].fill_(1)
            net.head[-1].bias[-1] = torch.tensor(3.).log()
            x = torch.randn(2, 4, WIDTH+773)
            valid = torch.tensor([[True]*4, [True, True, False, False]])
            torch.testing.assert_close(net(x, valid), valid[..., None].expand(-1, -1, 3).float())
            net.choice = "mean"
            torch.testing.assert_close(net(x, valid), .5*valid[..., None].expand(-1, -1, 3))

    def test_reject_development_and_relabelled_clips(self):
        import torch
        from experiments.neural.code_teacher import indices
        for name in ("05-0001", "02-0001"):
            with self.assertRaises(ValueError):
                indices(dict(names=[name], split=torch.tensor([0])))
