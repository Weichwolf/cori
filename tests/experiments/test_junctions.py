# SPDX-License-Identifier: GPL-3.0-only
"""Test pause supervision, export and identical blind trials."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class JunctionTests(unittest.TestCase):
    def test_activity_and_missing_pitch(self):
        from experiments.neural.junction_trials import targets
        hz = np.zeros(100)
        hz[:20] = 200
        db = np.full(100, -80.)
        db[:20] = -20
        db[20:26] = -26
        db[50:56] = -42
        left = (0, .2, "one")
        right = (.8, 1., "two")
        row = targets(hz, db, left, right)
        self.assertEqual(row[:2], (200, -20))
        self.assertTrue(np.isnan(row[2]))
        self.assertEqual(row[-2:], (0, 1))
        hz[50:56] = 180
        self.assertEqual(targets(hz, db, left, right)[-2:], (0, 0))
        self.assertEqual(targets(hz, db, left, (.2, .4, "two"))[-2:], (0, 0))

    def test_masked_loss(self):
        import torch
        from experiments.neural.junction_trials import BINS, objective
        z = torch.zeros(2, BINS+6, requires_grad=True)
        y = torch.ones(2, 6)
        y[0, 0] = torch.nan
        loss = objective(z, torch.zeros(2, dtype=torch.long), torch.ones(2, BINS-1), y, "joint")
        loss.backward()
        self.assertTrue(z.grad.isfinite().all())
        self.assertEqual(z.grad[0, BINS], 0)
        self.assertTrue(z.grad[1, BINS:].ne(0).all())

    def test_export(self):
        import torch
        from experiments.neural.junction_trials import BINS, gap_weights
        from inference.models.reading_punctuation import network
        model = network(12, 8).eval()
        combined = network(12, 8).eval()
        combined[-1] = torch.nn.Linear(8, BINS+6)
        model.load_state_dict(gap_weights(combined.state_dict()))
        x = torch.randn(5, 12)
        torch.testing.assert_close(model(x), combined(x)[:, :BINS])

    def test_identical_after_matching(self):
        from scipy.io import wavfile
        from experiments.evaluation.listening_pairs import pairs
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (1, 2):
                folder = root/str(n)
                folder.mkdir()
                clip = np.arange(400, dtype=np.int16)*n
                wavfile.write(folder/"same.wav", 22050, clip)
                wavfile.write(folder/"other.wav", 22050, clip[::n])
                cases = {k: dict(text=k) for k in ("same", "other")}
                (folder/"report.json").write_text(json.dumps(dict(sha256=str(n), cases=cases)))
            pairs(root/"1", root/"2", root/"pairs", 12)
            key = json.loads((root/"pairs/key.json").read_text())
            self.assertEqual(key["identical"], ["same"])
