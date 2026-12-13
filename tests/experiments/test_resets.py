# SPDX-License-Identifier: GPL-3.0-only
"""Sentence onset clock, level and training contracts."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class ResetTests(unittest.TestCase):
    def test_edges_exclude_silence_and_other_clauses(self):
        from inference.models.reading_resets import sides
        words = np.repeat(np.arange(5), 20)
        speech = np.ones(len(words), dtype=bool)
        speech[34:40] = False
        before, after = sides(words, speech, 2, 1, 4, .01)
        np.testing.assert_array_equal(before, np.arange(20, 34))
        np.testing.assert_array_equal(after, np.arange(40, 70))

    def test_measurement_and_unvoiced_mask(self):
        from experiments.neural.reset_targets import change
        words = np.repeat([0, 1], 40)
        active = np.ones(80, dtype=bool)
        active[30:40] = False
        data = (words, active, None, 16000, .01)
        pitch = np.repeat([120., 240.], 40)
        power = np.repeat([1., 10.], 40)
        result = change(data, (pitch, power), 0, 1, 2)
        np.testing.assert_allclose(result, [100, 1200, 10])
        pitch[40:] = 0
        self.assertTrue(np.isnan(change(data, (pitch, power), 0, 1, 2)[1]))

    def test_punctuation_indices(self):
        from inference.models.reading_resets import locations
        result = list(locations("Wait, are we late? He paused. No."))
        self.assertEqual([r[:3] for r in result], [(1, 4, 6), (4, 6, 7)])

    @staticmethod
    def frames(lengths):
        from inference.models.control_frames import expand
        phones = np.zeros((len(lengths), 11), dtype=np.float32)
        phones[::2, 2] = 1
        phones[1::2, 2] = 2
        phones[1::2, 7] = 1
        return expand(phones, np.array(lengths))

    def test_adjust_preserves_speech_clock_and_tapers(self):
        from inference.models.reading_resets import adjust, clock, HOP
        x = self.frames([5, 40, 20, 80, 5])
        with patch('inference.models.reading_resets.analyze', return_value=np.ones((len(x), 3))), \
                patch('inference.models.reading_resets.predict', return_value=[(10000*HOP, 120., 2.)]):
            out = adjust(None, x, 1, "Wait. Go.", False, {"size": 30})
        self.assertEqual(len(out), 160)
        self.assertEqual(clock(out)[-1], 1)
        self.assertTrue((out[45:75, 2] == 1).all())
        np.testing.assert_allclose(7*np.exp(out[45:75, -2]), 30., rtol=1e-6)
        self.assertTrue((out[:75, -4] == 0).all())
        self.assertAlmostEqual(out[75, -4], 2.)
        self.assertAlmostEqual(out[75, -3], .5*np.log(2))
        self.assertEqual(out[-10, -3], 0.)

    def test_stream_never_shortens_emitted_gap(self):
        from inference.models.reading_resets import adjust
        history = {}
        x = self.frames([5, 40, 12])
        with patch('inference.models.reading_resets.analyze', return_value=np.ones((len(x), 3))), \
                patch('inference.models.reading_resets.predict', return_value=[(-250., 0., 0.)]) as fn:
            adjust(None, x.copy(), 1, "“Wait!”", False, {"size": 30}, history)
            out = adjust(None, x.copy(), 1, "Go.", False, {"size": 30}, history)
        self.assertEqual(len(out), len(x))
        self.assertEqual(fn.call_args.args[0][0][4:6], [True, False])

    def test_zero_clock_head_needs_no_acoustic_pass(self):
        from inference.models.reading_resets import adjust, network, SCALE
        x = self.frames([5, 40, 20, 80, 5])
        config = dict(size=21, width=8, states=[network(21, 8).state_dict()], scale=SCALE)
        out = adjust(None, x.copy(), 1, "Wait. Go.", False, config)
        np.testing.assert_array_equal(np.delete(out, -4, axis=1), x)
        self.assertFalse(out[:, -4].any())

    def test_reject_development_cache(self):
        from experiments.neural.reset_trials import tensors
        with self.assertRaisesRegex(ValueError, "Development"):
            tensors([dict(name="211-0031")])
