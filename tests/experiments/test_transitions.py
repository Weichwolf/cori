# SPDX-License-Identifier: GPL-3.0-only
"""Check quote transitions and reconstruction of lost inventory word boundaries."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TransitionTests(unittest.TestCase):
    def test_locality(self):
        import torch
        from inference.models.reading_dialogue import Transition, WIDTH, switches, positions
        q = torch.tensor([[0, 0, 0, 1, 1, 1, 0]])
        valid = torch.arange(7)[None] < 6
        self.assertEqual(switches(q, valid).tolist(), [[0, 0, 1, 0, 0, 0]])
        self.assertEqual(positions(q, valid).abs().sum(-1).tolist(), [[0, 1, 1, 1, 1, 0, 0]])
        x = torch.randn(1, 7, WIDTH+772)
        x[..., -1] = q
        x[..., -3:-1] = .75
        for depth in (0, 1, 2):
            net = Transition(16, depth).eval()
            with torch.no_grad():
                self.assertFalse(net(x, valid).any())
                net.head.bias.fill_(4.)
                y = net(x, valid)
                self.assertFalse(y[:, [0, 5, 6]].any())
                self.assertTrue((y[:, 1:5, 1:] == .25).all())
                torch.testing.assert_close(y[:, :6], net(x[:, :6], valid[:, :6]))

    def test_groups_and_metrics(self):
        import torch
        from training.fit.transition_trials import groups, measure
        parts = [(["a"], ".", "", False), (["b"], ".", ".", False), (["c"], ".", "", True)]
        train, held = groups(parts, "cpu")
        self.assertEqual(train.tolist(), [[0, 1]])
        self.assertEqual(held.tolist(), [[2, -1]])
        rows = torch.ones(1, 4, 11)*3
        rows[..., 10] = torch.tensor([0, 1, 0, 0])
        out = torch.zeros(1, 4, 3)
        out[0, 1, 1] = .5
        out.requires_grad_()
        loss, stats = measure(rows, out, 1.)
        self.assertAlmostEqual(float(stats[4].detach()), 86.56, places=2)
        self.assertEqual(float(stats[5].detach()), 0.)
        loss.backward()
        self.assertTrue(out.grad.isfinite().all())

    @unittest.skipUnless(find_spec("vosk"), "Optional inventory reader")
    def test_insertion_offsets(self):
        from training.corpus.inventory_joins import corrected
        from training.fit.dialogue_trials import restore
        from training.corpus.joined_inventory import restore_breaks
        row = dict(text="he saidrunrun now.", id="01-0001", track=1, role="inventory")
        source = "He said—“Run—run now.”"
        repaired, = corrected(source, [row])
        self.assertEqual(repaired["text"], "he said run run now.")
        for width in (1, 2):
            if width == 2:
                repaired.update(text=restore_breaks(row["text"], repaired["splits"]), split_width=2)
            result, = restore(source, [repaired])
            self.assertEqual(result[1], [False, False, True, True, True])
        self.assertEqual(list(corrected("D—n the fellow.", [dict(row, text="dn the fellow.")])), [])
        with self.assertRaises(ValueError):
            list(corrected(source, [dict(row, role="holdout")]))

    @unittest.skipUnless(find_spec("parselmouth"), "Optional playback measurements")
    def test_paired_passages(self):
        from experiments.neural.transition_playback import paired
        rows = [dict(key=k, pitch=dict(old=-10, new=8)) for k in ("first", "first", "second")]
        rows.append(dict(key="third", pitch={}))
        self.assertEqual(paired(rows, "pitch", "old", "new"), (2, 2, [-2., -2.]))
