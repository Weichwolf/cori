# SPDX-License-Identifier: GPL-3.0-only

import unittest

import numpy as np

from experiments.neural.inflection_ceiling import track
from experiments.neural.vocos_pitch_matched import pitch_mapping, pitch_shift
from inference.models.control_frames import expand
from inference.models.vocoder import RATE, STEP


class PitchMatchedTargetsTest(unittest.TestCase):
    def test_mapping_requires_a_whole_matching_word(self):
        phones = np.zeros((3, 10), dtype=np.float32)
        phones[:, 2] = [1, 2, 3]
        phones[:, 7] = [1, 0, 1]
        frames = expand(phones, np.array([2, 3, 2]))
        labels = np.array(["a", "b", "other"])
        source_frames = np.array([-1, 0, 0, 0, 1, 1, 2, 2, 3])
        forward, inverse = pitch_mapping(frames, labels, np.array([1, 0, 1]),
                                         np.array([1, 2, 9]), source_frames, 0, 0, 8)
        np.testing.assert_array_equal(forward, [1, 3, 4, 5, 5, -1, -1])
        np.testing.assert_array_equal(inverse, [-1, 0, 1, 1, 2, 4, -1, -1])

    def test_resynthesis_changes_pitch_and_preserves_sample_count(self):
        samples = np.arange(60*STEP)/RATE
        sound = .2*np.sin(2*np.pi*185*samples)+.06*np.sin(4*np.pi*185*samples)
        times = np.arange(60)*STEP/RATE
        pitch = track(sound, RATE, times, 485.)
        shift = np.full(len(pitch), 250.)
        reconstructed, raised = pitch_shift(sound, pitch, shift)
        self.assertEqual(reconstructed.shape, sound.shape)
        self.assertEqual(raised.shape, sound.shape)
        observed = track(raised, RATE, times, 485.)[10:-10]
        np.testing.assert_allclose(np.median(observed), 185*2**(250/1200), rtol=.02)
