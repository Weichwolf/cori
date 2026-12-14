# SPDX-License-Identifier: GPL-3.0-only
import unittest

import torch

from inference.playback.reading_pauses import PCM_FRAME
from inference.vocos_controls import Capture, edit_pauses


class ControlsTest(unittest.TestCase):
    def test_carry_and_removal(self):
        capture = Capture()
        capture.frames = 12
        capture.windows.append({"mel": torch.zeros(1, 5, 80)})
        capture.schedule(2, [(0, 3, 0), (4, 5, 0)])
        self.assertEqual(capture.edits, [(5, 8, 0), (9, 10, 0)])
        raw = [bytes([i])*PCM_FRAME for i in range(12)]
        result = b"".join(edit_pauses(b"".join(raw), capture.edits, False))
        self.assertEqual(result, b"".join(raw[:5]+raw[8:9]+raw[10:]))

    def test_invalid_schedule(self):
        for edits in ([(0, 4, 1)], [(1, 2, -1)], [(0, 2, 1), (1, 2, 3)]):
            with self.assertRaises(ValueError):
                list(edit_pauses(bytes(3*PCM_FRAME), edits, False))
