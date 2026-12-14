# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import torch

from inference.models.control_frames import expand
from inference.models.reading_context_decoder import AcousticContext


class AcousticContextTests(unittest.TestCase):
    def test_phone_grouping_and_acoustic_padding(self):
        # The two middle phones share a label and have different durations.
        phones = np.zeros((4, 10), dtype=np.float32)
        phones[:, 2] = [1, 5, 5, 7]
        controls = torch.from_numpy(expand(phones, np.array([3, 2, 5, 4])))[None]
        hidden = torch.arange(14*12, dtype=torch.float32).reshape(1, 14, 12)/168
        valid = torch.ones(1, 14, dtype=torch.bool)
        pad_hidden = torch.cat((hidden, torch.ones(1, 12, 12)), dim=1)
        pad_controls = torch.cat((controls, torch.zeros(1, 12, 12)), dim=1)
        pad_valid = torch.cat((valid, torch.zeros(1, 12, dtype=torch.bool)), dim=1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(891)
            for phone in (False, True):
                net = AcousticContext(12, 8, phone).eval()
                self.assertTrue(torch.equal(net(hidden, controls, valid), hidden))
                if phone:
                    self.assertEqual(net.groups(controls, valid)[0].tolist(),
                                     [0]*3 + [1]*2 + [2]*5 + [3]*4)
                net.output.weight.normal_(0, .1)
                original = net(hidden, controls, valid)
                padded = net(pad_hidden, pad_controls, pad_valid)
                self.assertFalse(torch.equal(original, hidden))
                torch.testing.assert_close(padded[:, :14], original, rtol=1e-6, atol=1e-6)
                self.assertTrue(torch.equal(padded[:, 14:], pad_hidden[:, 14:]))
