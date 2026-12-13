# SPDX-License-Identifier: GPL-3.0-only
"""Check passage separation, causality and masking for contextual readings."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class HistoryTests(unittest.TestCase):
    def test_pair_split(self):
        from experiments.neural.history_data import pairs
        def item(name, text):
            return name, [(s.split(), ".") for s in text.split("/")], None
        rows = [item("01-0001", "a b c/a b c"), item("02-0001", "a b c/d e f"),
                item("02-0002", "a b c/d e f"), item("03-0001", "d e/f g h")]
        self.assertEqual(pairs(rows), [[], [], [[(1, 3), (2, 3)]]])
        with self.assertRaises(ValueError):
            pairs([item("05-0001", "a b c")])

    def test_chunked_state_matches_whole_passage(self):
        import torch
        from inference.models.reading_history import History, predict, WIDTH
        torch.manual_seed(661)
        nets = [History(8, True) for _ in range(2)]
        for net in nets:
            torch.nn.init.normal_(net.head[-1].weight)
        config = dict(width=8, contextual=True, states=[n.state_dict() for n in nets])
        rows = torch.randn(4, WIDTH+769)
        base = torch.randn(4, 5)
        parts = [(["a", "b"], ".", ""), (["c", "d"], ".", ".")]
        full = predict(rows, parts, base, config, None)
        state = {}
        first = predict(rows[:2], parts[:1], base[:2], config, state)
        self.assertFalse(torch.equal(state[0], state[1]))
        last = predict(rows[2:], parts[1:], base[2:], config, state)
        torch.testing.assert_close(full, torch.cat([first, last]))
        self.assertFalse(torch.allclose(last, predict(rows[2:], parts[1:], base[2:], config, {})))
        config["contextual"] = False
        torch.testing.assert_close(predict(rows, parts, base, config, None)[2:],
                                   predict(rows[2:], parts[1:], base[2:], config, None))

    def test_paired_voicing_requires_both_occurrences(self):
        import torch
        from experiments.neural.history_trials import contrast
        rows = torch.full((2, 4, 11), 3.)
        offsets = torch.tensor([[1, 0]])
        scores = torch.zeros(2, 4, 3)
        scores[0, 0] = 1
        scores[1, 2, 1] = 1
        self.assertGreater(contrast(scores, rows, offsets)[0], 0)
        rows[0, 3, 8] = 1
        self.assertEqual(contrast(scores, rows, offsets)[0], 0)

    def test_panel_requires_frozen_audio_and_controls(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.neural.history_panel import verify
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"complete.json").write_text("[[[1, 0], [2, 3]]]")
            held = [[[1, 0], [2, 3]]]
            for suffix in (".wav", ".npy", ".gain.npy"):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    verify(folder, held, ["1"])
                (folder/("1"+suffix)).touch()
            verify(folder, held, ["1"])
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                verify(folder, [], ["1"])
