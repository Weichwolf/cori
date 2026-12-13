# SPDX-License-Identifier: GPL-3.0-only
"""Joint sentence choice, timing and partition invariants."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class RhythmTests(unittest.TestCase):
    def test_exclude_development(self):
        from experiments.neural.rhythm_data import training
        training("01-0001")
        for name in ("05-0001", "110-0001", "211-0001", "326-0001"):
            with self.assertRaisesRegex(ValueError, "Development"):
                training(name)

    def test_joint_cannot_select_different_time_and_pitch(self):
        import torch
        from experiments.neural.rhythm_trials import density
        rows = torch.zeros(1, 1, 11)
        rows[..., 0] = 100.
        rows[..., 5] = 100*np.exp(.2)
        rows[..., 3:5] = rows[..., 8:10] = 3
        rows[..., 6:8] = -.5
        mu = torch.tensor([[[[1., 1., 1.]], [[-1., -1., -1.]]]])
        logits = torch.zeros(1, 2)
        outputs = mu, torch.full_like(mu, .2), logits, logits
        self.assertGreater(density(rows, outputs, False), density(rows, outputs, True)+10)

    def test_chapter_normalization_leaves_held_labels_and_inputs_untouched(self):
        import torch
        from experiments.neural.rhythm_trials import normalize
        rows = torch.ones(5, 11)
        rows[:, 5] = torch.tensor([2., 6., 3., 10., 20.])
        tracks = torch.tensor([1, 1, 3, 2, 2])
        actual = normalize(rows, tracks, tracks == 2)
        torch.testing.assert_close(actual[:, 5], torch.tensor([.5, 1.5, 1., 10., 20.]))
        torch.testing.assert_close(rows[:, :5], actual[:, :5])
        torch.testing.assert_close(rows[:, 6:], actual[:, 6:])
        self.assertEqual(rows[0, 5], 2.)

    def test_calibration_requires_distinct_inventory_clips_and_identical_marks(self):
        from experiments.neural.rhythm_variation import pairs
        clause = [0, 1, 2, 3, ["are", "you", "sure"], "?"]
        other = [*clause[:-1], "."]
        data = {"01-0001": [clause, clause], "01-0002": [other], "05-0002": [clause]}
        self.assertFalse(pairs(data))
        data["02-0001"] = [clause]
        self.assertEqual([name for name, _ in pairs(data)["pair-000"]], ["01-0001", "02-0001"])

    def test_independent_priors(self):
        import torch
        from inference.models.reading_rhythm import expected
        mu = torch.tensor([[[[1., 1., 1.]], [[-1., -1., -1.]]]])
        logits = torch.tensor([[50., -50.]])
        scores = expected((mu, torch.ones_like(mu), logits, -logits))
        torch.testing.assert_close(scores, torch.tensor([[[1., -1., -1.]]]))

    def test_rounded_training_matches_playback_and_masks_padding(self):
        import torch
        from experiments.neural.rhythm_trials import timing, HOP
        from inference.models.reading_prominence import apply
        phones = np.zeros((6, 8), dtype=np.float32)
        phones[:, 2] = [1, 2, 3, 1, 4, 1]
        phones[[1, 4], 7] = 1
        lengths = np.array([5, 2, 2, 23, 19, 7])
        scores = torch.tensor([[[-1., 0., 0.], [.9, .5, 0.], [1., 1., 1.]]], requires_grad=True)
        counts, shift = apply(phones, lengths, 1, scores.detach().numpy()[0, :2], "both")
        np.testing.assert_array_equal(counts[[0, 3, 5]], lengths[[0, 3, 5]])
        self.assertEqual(len(shift), counts.sum())
        rows = torch.zeros(1, 3, 11)
        rows[0, :2, 0] = torch.tensor([4., 19.])*HOP
        rows[0, :2, 10] = torch.tensor([2., 1.])
        rows[0, :2, 5] = torch.tensor([4., 19.])*HOP
        loss, (mae, _, changed) = timing(rows, scores)
        self.assertAlmostEqual(mae.item(), (counts[4]-19)*HOP/2, places=4)
        self.assertEqual(changed.item(), 50.)
        loss.backward()
        self.assertNotEqual(scores.grad[0, 1, 0], 0.)
        self.assertFalse(scores.grad[0, 2].any())

    def test_playback_matches_training_expectation(self):
        import torch
        from inference.models.reading_rhythm import Rhythm, expected
        from inference.models.reading_prominence import WIDTH, sentence_model
        for separate in (True, False):
            model = Rhythm(16, 1, 3, separate).eval()
            net = sentence_model(dict(width=16, depth=1, components=3, separate=separate, rhythm=True)).eval()
            net.load_state_dict(model.state_dict())
            x = torch.randn(2, 3, WIDTH+773)
            valid = torch.tensor([[True, True, False], [True, True, True]])
            with torch.no_grad():
                y = net(x, valid)
                torch.testing.assert_close(expected(model(x, valid)), y)
                self.assertFalse(y[~valid].any())
