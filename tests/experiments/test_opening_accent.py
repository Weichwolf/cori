# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import torch

from experiments.evaluation.opening_accent import locations
from inference.models.control_frames import expand
from inference.models.reading_opening import Opening, opening, retime


class OpeningAccentTest(unittest.TestCase):
    def test_content_and_contrast(self):
        self.assertEqual(opening(["she", "was", "not", "ready"]), 2)
        self.assertEqual(opening(["the", "train", "is", "late"]), 1)
        self.assertIsNone(opening(["and", "it", "was", "the", "train"]))

    def test_window_offsets_and_short_sentence(self):
        text = "She ran. The wind was cold. Never go alone again!"
        tokens = "she ran the wind was cold never go alone again".split()
        self.assertEqual(locations(text, tokens, {}), [3, 6])
        with self.assertRaises(ValueError):
            locations(text, tokens[:-1], {})

    def test_new_network_starts_at_parent(self):
        x = torch.randn(4, 3)
        torch.testing.assert_close(Opening(3, 8)(x), torch.zeros_like(x))

    def test_only_selected_speech_moves(self):
        phone = np.zeros((6, 11), dtype=np.float32)
        phone[:, 2] = [1, 2, 3, 1, 4, 1]
        phone[:, 7] = [0, 1, 0, 0, 1, 0]
        counts = np.array([3, 6, 4, 9, 7, 8])
        frames = expand(phone, counts)
        words = np.repeat([-1, 0, 0, 0, 1, 1], counts)
        changed = retime(frames, words, 1, {0: np.log(1.2)})
        np.testing.assert_array_equal(changed[:3], frames[:3])
        np.testing.assert_array_equal(changed[15:], frames[13:])
        np.testing.assert_array_equal(retime(frames, words, 1, {0: 0.}), frames)
