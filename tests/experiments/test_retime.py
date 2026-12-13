# SPDX-License-Identifier: GPL-3.0-only
"""Check that acoustic supervision never crosses phones or padding."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural reader")
class RetimeTests(unittest.TestCase):
    def test_compose_rejects_changes_outside_the_acoustic_decoder(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import torch
        from experiments.neural import acoustic_boundaries

        parent = {"net": {"back.weight": torch.ones(2), "front.weight": torch.zeros(2)},
                  "vocab": {"#": 1}, "roles": {"seed": ("fixed", 1)}}
        pitch = dict(parent, word_accents={"bias": torch.ones(1)})
        acoustic = dict(parent, net={**parent["net"], "back.weight": torch.zeros(2)},
                        corpus_trial={"seed": 573})
        with TemporaryDirectory() as directory:
            files = Path(directory)
            torch.save(parent, files/"parent.pt")
            torch.save(pitch, files/"pitch.pt")
            torch.save(acoustic, files/"acoustic.pt")
            with patch.object(acoustic_boundaries, "PARENT", files/"parent.pt"):
                output = files/"combined.pt"
                acoustic_boundaries.compose(files/"acoustic.pt", files/"pitch.pt", output)
                combined = torch.load(output, weights_only=True)
                torch.testing.assert_close(combined["net"], acoustic["net"])
                torch.testing.assert_close(combined["word_accents"], pitch["word_accents"])
                written = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    acoustic_boundaries.compose(files/"acoustic.pt", files/"pitch.pt", output)
                self.assertEqual(output.read_bytes(), written)
                acoustic["net"]["front.weight"] = torch.ones(2)
                torch.save(acoustic, files/"acoustic.pt")
                with self.assertRaisesRegex(ValueError, "acoustic decoder"):
                    acoustic_boundaries.compose(files/"acoustic.pt", files/"pitch.pt", files/"wrong.pt")

    def test_periodicity_floor_uses_fractional_pitch_and_backpropagates(self):
        import torch
        from experiments.neural.acoustic_boundaries import lost_periodicity, periodicity
        from inference.models.vocoder import RATE, STEP

        pitch = 227.
        times = torch.arange(20*STEP)/RATE
        tone = torch.sin(2*torch.pi*pitch*times)
        hz = torch.full((20,), pitch)
        mask = torch.zeros(20, dtype=torch.bool)
        mask[4:-4] = True
        expected = periodicity(tone, hz)
        self.assertGreater(float(expected[mask].min()), .99)
        target = (hz, expected, mask)
        self.assertEqual(float(lost_periodicity(.7*tone, target)), 0.)

        detuned = torch.sin(2*torch.pi*170.*times).requires_grad_()
        loss = lost_periodicity(detuned, target)
        self.assertGreater(float(loss.detach()), .75)
        loss.backward()
        self.assertTrue(torch.isfinite(detuned.grad).all())
        self.assertGreater(float(detuned.grad.norm()), 0.)

    def test_discard_whole_mismatch_preserve_repeats(self):
        from experiments.neural.retime_data import matches
        predicted = np.zeros((7, 8))
        predicted[:, 2] = [1, 2, 3, 1, 2, 2, 1]
        predicted[[1, 4], 7] = 1
        onset = np.array([1, 0, 0, 1, 0])
        ids = np.array([2, 4, 1, 2, 2])
        labels = np.array(["a", "b", "#", "a", "a"])
        self.assertEqual(list(matches(predicted, ids, onset, labels, 1)), [(4, 3), (5, 4)])

    def test_voiced_ranks_and_missing_support(self):
        from experiments.neural.retime_data import map_phase
        pred = np.array([False, True, True, False])
        ref = np.array([True, True, False, False])
        ids, keep = map_phase(pred, ref)
        self.assertEqual(ids.tolist(), [0, 0, 1, 3])
        self.assertEqual(keep.tolist(), [False, True, True, True])
        _, keep = map_phase(pred, np.zeros(3, bool))
        self.assertEqual(keep.tolist(), [True, False, False, True])

    def test_keep_predicted_shifts_and_unmatched_lengths(self):
        from inference.models.control_frames import expand
        from experiments.neural.retime_data import retime
        features = np.zeros((3, 11))
        features[:, 2] = [1, 4, 5]
        x = expand(features, np.array([3, 4, 5]))
        x[:, -3] = np.arange(len(x))
        clocks, spans = retime(x, [(1, 0)], np.array([-1, 0, 0, 1]))
        self.assertEqual(spans, [(1, slice(1, 3))])
        z, ends = clocks[1]
        self.assertEqual(ends.tolist(), [0, 3, 5, 10])
        self.assertEqual(z[:, -3].tolist(), [0, 1, 2, 4, 6, 7, 8, 9, 10, 11])

    def test_release_gate(self):
        import torch
        from inference.models.reading_codec import release_gate
        x = torch.zeros(1, 16, 10)
        valid = torch.arange(16)[None] < 15
        x[0, :, 2] = 4
        x[0, 4:9, 8] = 1
        x[0, 13:, 3] = 1
        g = release_gate(x, valid, torch.tensor([4]), 1)
        self.assertEqual(g[0, 6, 0], 1)
        self.assertEqual(g[0, 1, 0], 0)
        self.assertGreater(g[0, 13, 0], 0)
        self.assertEqual(g[0, 15, 0], 0)
        self.assertEqual(release_gate(x, valid, torch.tensor([5]), 1).sum(), 0)

    def test_padding_is_excluded_from_statistics(self):
        import torch
        from experiments.neural.retime_trials import motion, average
        x = torch.randn(1, 18, 80)
        y = x.clone()
        y[:, -3:] = 100
        valid = torch.arange(18)[None] < 15
        self.assertEqual(average(x-y, valid), 0)
        self.assertEqual(motion(x, y, valid), 0)
