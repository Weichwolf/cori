# SPDX-License-Identifier: GPL-3.0-only
"""Tests for the isolated training oracle and fixed-gap clock."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch") and find_spec("parselmouth"), "Optional acoustic training")
class Oracle(unittest.TestCase):
    def test_partition(self):
        from experiments.neural.oracle_data import panel
        from experiments.neural.response_mel import original
        with patch("experiments.neural.oracle_data.sample", return_value={"bad": ("05-0011",)}):
            with self.assertRaises(ValueError):
                panel()
        with self.assertRaises(ValueError):
            original("326-0020", [])

    def test_allocation(self):
        from experiments.neural.oracle_render import allocate
        for size in (2, 6, 7, 15, 100):
            counts = allocate(np.array([2, 15, 7]), size)
            self.assertGreaterEqual(min(counts), 2)
            self.assertEqual(sum(counts), max(6, size))

    def test_pause_preserved(self):
        from experiments.neural.oracle_render import expand, retime, word_clock, RATE, STEP
        phones = np.zeros((6, 10))
        phones[:, 2] = [1, 2, 3, 1, 4, 1]
        phones[[1, 4], 7] = 1
        x = expand(phones, np.array([3, 5, 6, 15, 8, 7]))
        frames = np.column_stack([x[:, :-2], np.zeros(len(x)), x[:, -2:]]).astype(np.float32)
        new = retime(frames, 1, np.array([16, 5])*STEP/RATE)
        self.assertEqual((new[:, 2] == 1).sum(), 25)
        np.testing.assert_array_equal(np.bincount(word_clock(new)[new[:, 2] != 1]), [16, 5])

    def test_offsets(self):
        from experiments.neural.oracle_scale import offsets
        delta = np.repeat([-1., 1.], 10)
        active = np.ones(20, dtype=bool)
        active[0] = False
        delta[0] = 100
        grouped = offsets(delta, active, np.repeat([0, 1], 10))
        np.testing.assert_allclose(grouped[[5, 15]], [-1, 1])
        single = offsets(delta, active, np.zeros(20, dtype=int))
        np.testing.assert_allclose(single[[5, 15]], 1/19)

    def test_pitch_contrast(self):
        import torch
        from experiments.neural.word_contrast import contrast
        from experiments.neural.reliable_score import movement
        rows = torch.zeros(1, 5, 11)
        rows[0, :4, 3:5] = rows[0, :4, 8:10] = 3
        rows[0, 2:4, 10] = 1
        shifts = torch.zeros(1, 5, 3, requires_grad=True)
        rows[0, :2, 1:3] = .5
        rows[0, 4, 1:3] = 100
        self.assertEqual(float(contrast(rows, shifts, "clause").detach()), 0)
        step = contrast(rows, shifts, "step")
        self.assertAlmostEqual(float(step.detach()), .125)
        step.backward()
        self.assertEqual(float(shifts.grad[0, -1].abs().sum()), 0)
        valid = rows[0, :, 3:5].numpy() > 0
        parts = [[None]*4+[[0, 1]], [None]*4+[[0, 1, 2]]]
        values = np.stack([rows[0, :, i:i+2].numpy() for i in (6, 1)])
        scores = movement(values, valid, parts)
        np.testing.assert_allclose(scores["step"], [[0, .5, 0]])
        np.testing.assert_allclose(scores["clause"], np.zeros((1, 4)))
