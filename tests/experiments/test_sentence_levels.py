# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.evaluation.sentence_levels import adjust, score
from experiments.neural.sentence_levels import level, policy


class SentenceLevelsTest(unittest.TestCase):
    def test_cap_carries_across_clause_and_resets_at_paragraph(self):
        x = torch.tensor([[[1.], [0.], [0.], [0.]]])
        gain = policy(None, x, torch.tensor([[1, 2, 0, 1]]), threshold=1.)
        self.assertEqual(gain.tolist(), [[0., -2., -2., 0., 0.]])

    def test_peak_guard_and_silence(self):
        x = np.array([0, -32768, 16384, 0], dtype=np.int16)
        y, = adjust([x], [2.])
        self.assertEqual(y.tolist(), [0, -32000, 16000, 0])

    def test_meter_ignores_silent_windows(self):
        x = np.repeat([0., .25, .5], 441)
        self.assertAlmostEqual(level(x, 22050)-level(x/2, 22050), 20*np.log10(2))
        self.assertEqual(level(x, 22050), level(x[441:], 22050))

    def test_missing_hash_rejected_before_reference_access(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"cases.json").write_text('{"a": {}}')
            (root/"frozen.json").write_text(json.dumps(dict(models=["parent"], files={})))
            with self.assertRaisesRegex(ValueError, "Incomplete frozen panel"):
                score(root, root/"absent")
